"""One Native proposer with private Draft pages for each Target engine.

This Greedy runtime uses a private Unix socket. Use either lossless CPU
staging or CUDA IPC for the large Target activation tensors. A Target waits
for its own in-flight batch; another Target can progress independently.
"""

import argparse
from contextlib import closing, nullcontext
import json
import logging
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
from queue import Empty, Queue
import threading
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu_worker import Worker as GPUWorker

from ..sd_pdv_motivation_discovery.config import DRAFTS, TARGET_REPO, snapshot


LOG = logging.getLogger(__name__)


def encode(tensor):
    value = tensor.detach().contiguous().cpu()
    return (str(value.dtype).split(".")[-1], tuple(value.shape),
            value.view(torch.uint8).numpy().tobytes())


def decode(frame, device):
    dtype, shape, data = frame
    if not data:
        return torch.empty(shape,dtype=getattr(torch,dtype),device=device)
    return torch.frombuffer(bytearray(data), dtype=getattr(torch, dtype)).reshape(
        shape).to(device=device)


def encode_ipc(tensor):
    from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

    rebuild,args=reduce_tensor(tensor)
    if rebuild is not rebuild_cuda_tensor or args[6]!=0:
        raise RuntimeError("CUDA IPC requires a GPU-0 view in the exporting Target namespace")
    return args


def open_ipc(args,source_ordinal):
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    # Serialized CUDA ordinals are local to the sender. Actor CUDA_VISIBLE_DEVICES
    # is its Draft UUID, then the Target UUIDs in registration order.
    remapped=(*args[:6],source_ordinal,*args[7:])
    return rebuild_cuda_tensor(*remapped)


def pack_control(values):
    """Stage small tensors with one host transfer and keep dtype alignment."""
    cursor,header,pieces=0,[],[]
    for key,value in values.items():
        flat=value.detach().contiguous().view(torch.uint8).reshape(-1)
        pad=(-cursor)%8
        if pad:
            pieces.append(torch.zeros(pad,dtype=torch.uint8,device=flat.device))
            cursor+=pad
        header.append((key,str(value.dtype).split(".")[-1],tuple(value.shape),
                       cursor,value.nbytes))
        pieces.append(flat)
        cursor+=value.nbytes
    packet=torch.cat(pieces).cpu().numpy().tobytes()
    return header,packet


def unpack_control(frame,device):
    header,packet=frame
    raw=torch.frombuffer(bytearray(packet),dtype=torch.uint8).to(device=device)
    return {key:raw[offset:offset+size].view(getattr(torch,dtype)).reshape(shape)
            for key,dtype,shape,offset,size in header}


class Proxy(BaseSpeculator):
    supports_mm_inputs = False
    draft_logits = None

    def __init__(self, config, device):
        self.device = device
        self.k = config.speculative_config.num_speculative_tokens
        self.num_query_per_req = self.k + 1
        self.lane = int(os.environ["SD4_SHARED_LANE"])
        self.conn = None
        self.tick = 0
        self.bytes = self.peer_bytes = self.wait = 0
        self.transport=os.environ.get("SD4_SHARED_TRANSPORT","cpu")
        self.control=os.environ.get("SD4_SHARED_CONTROL","fields")
        self.feature_buffers={}
        self.mapped_events=None
        self.capacity=config.scheduler_config.max_num_batched_tokens

    def load_model(self, target):
        del target

    def configure(self, blocks, count):
        if blocks.block_sizes != [16]:
            raise RuntimeError("Shared Draft requires a single 16-token Target page group.")
        self.blocks = blocks
        self.conn = Client(os.environ["SD4_SHARED_SOCKET"],
                           authkey=bytes.fromhex(os.environ["SD4_SHARED_KEY"]))
        self.conn.send(("register", self.lane, count, blocks.input_block_tables[0].shape[1]))
        if not self.conn.poll(120):
            raise TimeoutError("Shared Draft registration timed out")
        response=self.conn.recv()
        if response!=("registered",self.lane):
            raise RuntimeError(f"Shared Draft registration failed: {response!r}")

    def init_cudagraph_manager(self, cudagraph_mode):
        del cudagraph_mode

    def capture(self):
        pass

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, **kwargs):
        del attn_metadata, slot_mappings
        batch = input_batch
        n, t = batch.num_reqs, batch.num_tokens
        if (kwargs.get("dummy_run") or kwargs.get("is_profile") or
                (batch.req_ids and all(r.startswith("_warmup_") for r in batch.req_ids))):
            return torch.zeros((n, self.k), dtype=torch.int64, device=self.device)
        if kwargs.get("mm_inputs") is not None:
            raise RuntimeError("Shared Draft supports text only")
        started = monotonic()
        values = {
            k: getattr(batch, k)[:t] for k in ("input_ids", "positions")
        }
        idx = batch.idx_mapping[:n]
        values.update(
            seq_lens=batch.seq_lens[:n], sampled=num_sampled[:n],
            rejected=num_rejected[:n], last=last_sampled[idx],
            next=next_prefill_tokens[:, idx],
            temp=temperature[idx], seeds=seeds[idx],
            pages=self.blocks.input_block_tables[0][:n],
        )
        aux_count = len(aux_hidden_states or ())
        if aux_count:
            values.update({f"aux{i}": x[:t] for i, x in enumerate(aux_hidden_states)})
        else:
            values["last_hidden_states"] = last_hidden_states[:t]
        retained, registrations = {}, {}
        if self.transport in ("ipc","mapped","mapped_host"):
            for key,value in values.items():
                if not (key.startswith("aux") or key=="last_hidden_states"):
                    continue
                # Native forwards can return a graph-private allocation.
                # Keep an exportable, persistent buffer outside graph capture.
                if key not in self.feature_buffers:
                    self.feature_buffers[key]=torch.empty((self.capacity,*value.shape[1:]),
                                                            dtype=value.dtype,device=value.device)
                    registrations[key]=self.feature_buffers[key]
                view=self.feature_buffers[key][:t]
                view.copy_(value)
                retained[key]=view
        frames={}
        if self.transport in ("mapped","mapped_host"):
            # The Target waits for a reply before it uses these buffers again.
            # The reply is encoded on the host after the actor finishes.
            if self.transport=="mapped":
                if self.mapped_events is None:
                    self.mapped_events=torch.cuda.Event(interprocess=True)
                self.mapped_events.record()
                if self.tick==0:
                    frames["__event__"]=("ipc_event",self.mapped_events.ipc_handle(),0)
            for key,value in retained.items():
                handle=encode_ipc(registrations[key]) if key in registrations else None
                frames[key]=(self.transport,(handle,t),value.nbytes)
        else:
            frames.update({key:("ipc",encode_ipc(value),value.nbytes)
                           for key,value in retained.items()})
        remaining={key:value for key,value in values.items() if key not in retained}
        if self.control=="packed":
            # The blocking packed-control copy finishes earlier feature copies
            # on this Target stream before the mapped_host packet is sent.
            bundle=pack_control(remaining)
            frames["__control__"]=("packed",bundle,len(bundle[1]))
        else:
            frames.update({key:("cpu",encode(value),value.nbytes)
                           for key,value in remaining.items()})
        self.conn.send(("propose", self.lane, self.tick, batch.req_ids[:n],
                        batch.num_scheduled_tokens[:n].tolist(),
                        batch.seq_lens_cpu_upper_bound[:n].tolist(),
                        batch.is_prefilling_np[:n].tolist(),aux_count,frames))
        if not self.conn.poll(120):
            raise TimeoutError("Shared Draft did not retire the submitted round")
        reply = self.conn.recv()
        if reply[:2] != ("tokens", self.tick):
            raise RuntimeError(f"Shared Draft failed: {reply!r}")
        out = decode(reply[2], self.device)
        if out.shape != (n, self.k):
            raise RuntimeError("Shared Draft returned an invalid proposal shape")
        self.tick += 1
        self.bytes += sum(x[-1] for x in frames.values() if x[0] in ("cpu","packed")) + len(reply[2][-1])
        self.peer_bytes += sum(x[-1] for x in frames.values() if x[0] in ("ipc","mapped","mapped_host"))
        self.wait += monotonic() - started
        if self.tick in (1, 64) or self.tick % 512 == 0:
            LOG.warning("SD4 shared Target lane=%d batches=%d cpu_payload_bytes=%d "
                        "peer_payload_bytes=%d host_wait_s=%.4f",
                        self.lane,self.tick,self.bytes,self.peer_bytes,self.wait)
        return out


class Runner(GPUModelRunner):
    def __init__(self, config, device):
        super().__init__(config, device)
        self.speculator = Proxy(config, device)

    def initialize_kv_cache(self, config, *args, **kwargs):
        result = super().initialize_kv_cache(config, *args, **kwargs)
        if not kwargs.get("is_profiling"):
            self.speculator.configure(self.block_tables, config.num_blocks)
        return result


class Worker(GPUWorker):
    def _make_model_runner(self):
        return Runner(self.vllm_config, self.device)


class GreedyScheduler(AsyncScheduler):
    def add_request(self,request):
        params=request.sampling_params
        if params is None or params.temperature!=0 or request.resumable or request.use_structured_output:
            raise ValueError("The shared Draft pool supports non-resumable unstructured Greedy requests")
        return super().add_request(request)


def target_embeddings(device):
    from safetensors import safe_open
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, VocabParallelEmbedding,
    )

    root = snapshot(TARGET_REPO)
    weights = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    modules = []
    for name, cls in (("model.embed_tokens.weight", VocabParallelEmbedding),
                      ("lm_head.weight", ParallelLMHead)):
        with safe_open(root/weights[name], framework="pt", device="cpu") as source:
            weight = source.get_tensor(name)
            vocab, hidden = weight.shape
            with torch.device(device):
                module = cls(vocab, hidden, params_dtype=weight.dtype)
            module.weight.weight_loader(module.weight, weight)
        modules.append(module)
    return SimpleNamespace(model=SimpleNamespace(embed_tokens=modules[0]), lm_head=modules[1])


class Actor:
    def __init__(self, a):
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
        from vllm.v1.worker.workspace import init_workspace_manager
        from vllm.v1.worker.gpu.spec_decode import init_speculator
        from ..sd_pdv_phase2.placement import parameter_storage_bytes

        self.a = a
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        self.config = EngineArgs(
            model=str(snapshot(TARGET_REPO)), dtype="bfloat16",
            max_model_len=a.context, max_num_seqs=a.seqs*a.lanes,
            max_num_batched_tokens=a.batch*a.lanes, block_size=16,
            tensor_parallel_size=1, enable_prefix_caching=False, enable_chunked_prefill=True,
            compilation_config={
                "mode":0,"cudagraph_mode":a.draft_graph,
                **({"cudagraph_capture_sizes":[n*(a.k+1) for n in
                    (1,2,4,8,16,32,64,96) if n<=a.seqs*a.lanes]}
                   if a.draft_graph!="NONE" else {}),
            },
            enforce_eager=a.draft_graph=="NONE",
            speculative_config={
                "model":str(snapshot(DRAFTS[a.method])), "method":a.method,
                "num_speculative_tokens":a.k,
            },
        ).create_engine_config()
        self.registrations = {}
        self.calls = self.requests = self.merged = 0
        self.total_payload_bytes = self.peer_bytes = 0
        self.enqueue_wait_s = self.host_batch_s = 0.
        self.host_marshal_s = self.host_submit_s = self.host_result_s = 0.
        self.result_payload_bytes=0
        self.lane_batches = {}
        self.peer_features={}
        self.peer_events={}
        with set_current_vllm_config(self.config),torch.inference_mode():
            init_worker_distributed_environment(self.config, 0, a.rendezvous, 0)
            init_workspace_manager(self.device)
            self.draft = init_speculator(self.config, self.device, req_states=None)
            self.draft.load_model(target_embeddings(self.device))
        self.cache_ready = False
        self.capture=None
        if lib:=os.environ.get("SD4_ACTOR_CUPTI"):
            from .actor_trace import Capture
            self.capture=Capture(lib,os.environ["SD4_ACTOR_TRACE_OUT"],
                                 os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        print(json.dumps(dict(event="draft_actor", pid=os.getpid(), method=a.method, k=a.k,
                              visible=os.environ["CUDA_VISIBLE_DEVICES"],
                              draft_parameter_bytes=parameter_storage_bytes(self.draft.model),
                              target_transformer_allocations=0)), flush=True)

    def register(self, lane, count, width):
        if not 0 <= lane < self.a.lanes or lane in self.registrations:
            raise ValueError("Duplicate or invalid Target lane")
        if self.registrations and (count,width) not in self.registrations.values():
            raise ValueError("All Target lanes must use matching page geometry")
        self.registrations[lane] = count, width
        if not self.cache_ready:
            self.allocate(count, width)

    def allocate(self, count, width):
        from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups, get_kv_cache_groups
        from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
        from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec, init_attn_backend
        from vllm.v1.worker.gpu.block_table import BlockTables
        from vllm.v1.worker.gpu.input_batch import InputBuffers
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState
        from vllm.v1.worker.utils import allocate_kv_cache, bind_kv_cache_to_layers, map_kv_caches_to_kernel_blocks

        cfg, d = self.config, self.draft
        kv_specs = get_kv_cache_spec(cfg)
        resolve_kv_cache_layout(cfg,[["LBNHC"]],kv_specs.values())
        groups = get_kv_cache_groups(cfg, kv_specs)
        if not groups or any(g.kv_cache_spec.block_size != 16 for g in groups):
            raise RuntimeError("Shared Draft requires 16-token Draft pages in every group")
        # The Native layout determines all byte strides. Resize its block count
        # to the union of private logical Target ranges, not the Target KV bytes.
        total = count * self.a.lanes
        cfg.cache_config.num_gpu_blocks_override=total
        cache=get_kv_cache_config_from_groups(cfg,groups,8 << 30)
        if cache.num_blocks!=total:
            raise RuntimeError("Native Draft did not allocate the registered page ranges")
        geometry = cfg.cache_config.get_resolved_kv_cache_layout()
        sizes = [16]*len(groups)
        self.tables = BlockTables(sizes, d.max_num_reqs, d.max_num_tokens,
                                  [width]*len(groups), self.device)
        self.state = DefaultModelState(cfg, d.model, None, self.device)
        builders, _, kernel_sizes = init_attn_backend(cache, d.attn_vllm_config, self.device)
        d.set_attn(self.state, cache, self.tables, InputBuffers(d.max_num_reqs, d.max_num_tokens,
                                                               self.device), builders)
        kv = allocate_kv_cache(cache, self.device, geometry, kernel_sizes)
        self.kv = map_kv_caches_to_kernel_blocks(kv,(g for group in builders for g in group))
        bind_kv_cache_to_layers(self.kv,cfg.compilation_config.static_forward_context,1,
                                kv_cache_groups=cache.kv_cache_groups)
        self.temperature=torch.zeros(d.max_num_reqs,dtype=torch.float32,device=self.device)
        self.seeds=torch.zeros(d.max_num_reqs,dtype=torch.int64,device=self.device)
        d.init_cudagraph_manager(CUDAGraphMode[self.a.draft_graph])
        if self.a.draft_graph!="NONE":
            d.capture()
        self.cache_ready = True
        print(json.dumps(dict(event="draft_pages", blocks_per_target=count, total_blocks=total,
                              groups=len(groups), bytes=max(t.size for t in cache.kv_cache_tensors))),
              flush=True)

    def propose(self, messages, ready_times):
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        begin=monotonic()
        self.enqueue_wait_s+=sum(begin-t for t in ready_times)
        d = self.draft
        frames = []
        counts, spans, sequences, req_ids, prefill = [], [], [], [], []
        aux_count = messages[0][7]
        for _, lane, seq, ids, lengths, upper, is_prefilling, n_aux, payload in messages:
            if n_aux != aux_count or lane not in self.registrations:
                raise ValueError("Mismatched shared Draft payload")
            f = {}
            if "__event__" in payload:
                kind,handle,_=payload["__event__"]
                if kind!="ipc_event" or lane in self.peer_events:
                    raise ValueError("Invalid shared Draft CUDA event registration")
                self.peer_events[lane]=torch.cuda.Event.from_ipc_handle(
                    torch.device(f"cuda:{lane+1}"),handle)
            if lane in self.peer_events:
                self.peer_events[lane].wait(torch.cuda.current_stream(self.device))
            for key,(kind,value,size) in payload.items():
                if kind=="ipc":
                    f[key]=open_ipc(value,lane+1).to(self.device,non_blocking=True)
                    self.peer_bytes+=size
                elif kind in ("mapped","mapped_host"):
                    handle,t=value
                    slot=(lane,key)
                    if handle is not None and slot not in self.peer_features:
                        self.peer_features[slot]=open_ipc(handle,lane+1)
                    source=self.peer_features.get(slot)
                    if ((kind=="mapped" and lane not in self.peer_events) or
                            (kind=="mapped_host" and "__control__" not in payload) or
                            source is None or not 0<t<=len(source)
                            or source[:t].nbytes!=size):
                        raise ValueError("Invalid mapped Draft feature geometry")
                    f[key]=source[:t].to(self.device,non_blocking=True)
                    self.peer_bytes+=size
                elif kind=="ipc_event":
                    continue
                elif kind=="cpu":
                    f[key]=decode(value,self.device)
                    self.total_payload_bytes+=size
                elif kind=="packed":
                    f.update(unpack_control(value,self.device))
                    self.total_payload_bytes+=size
                else:
                    raise ValueError("Unknown Shared Draft tensor encoding")
            total, width = self.registrations[lane]
            # Preserve the null page. Offset only live (nonzero) page IDs.
            f["pages"] = torch.where(f["pages"] > 0, f["pages"] + lane * total, 0)
            if f["pages"].shape != (len(ids), width) or sum(lengths) != len(f["positions"]):
                raise ValueError("Invalid shared Draft geometry")
            frames.append(f)
            counts.append(len(ids))
            spans.extend(lengths)
            sequences.extend(upper)
            req_ids.extend((lane, rid) for rid in ids)
            prefill.extend(is_prefilling)
        n = sum(counts)
        tokens = sum(spans)
        if n > d.max_num_reqs or tokens > d.max_num_tokens:
            raise ValueError("Merged batch exceeds registered bounds")
        qstarts = np.concatenate(([0],np.cumsum(spans))).astype(np.int32)
        combine = lambda k: torch.cat([f[k] for f in frames], dim=1 if k=="next" else 0)
        batch = SimpleNamespace(req_ids=req_ids, num_reqs=n, num_tokens=tokens,
                                num_reqs_after_padding=n, num_tokens_after_padding=tokens,
                                num_scheduled_tokens=np.asarray(spans, dtype=np.int32),
                                idx_mapping=torch.arange(n,dtype=torch.int32,device=self.device),
                                idx_mapping_np=np.arange(n,dtype=np.int32),
                                is_prefilling_np=np.asarray(prefill,dtype=bool),
                                fast_prefill=None,
                                query_start_loc_np=qstarts, max_query_len=None, prompt_lens=None,
                                decode_graph_eligible=False,
                                dcp_local_seq_lens=None, dcp_local_seq_lens_cpu_upper_bound=None,
                                seq_lens_cpu_upper_bound=torch.tensor(sequences,dtype=torch.int32),
                                seq_lens=combine("seq_lens"), input_ids=combine("input_ids"),
                                positions=combine("positions"))
        batch.query_start_loc = torch.from_numpy(qstarts).to(self.device)
        pages = combine("pages")
        for target in self.tables.input_block_tables:
            target[:n].copy_(pages)
        attn, slots = None, None
        if self.a.method == "eagle3":
            for table in self.tables.block_tables:
                table.gpu[:n].copy_(pages)
            raw = self.tables.compute_slot_mappings(batch.idx_mapping, batch.query_start_loc,
                                                    batch.positions, tokens)
            tables = tuple(t[:n] for t in self.tables.input_block_tables)
            attn = self.state.prepare_attn(batch,CUDAGraphMode.NONE,tables,raw,
                                           d.attn_groups,d.kv_cache_config)
            slots = build_slot_mappings_by_layer(raw,d.kv_cache_config)
        aux = [combine(f"aux{i}") for i in range(aux_count)] or None
        self.temperature[:n].copy_(combine("temp"))
        self.seeds[:n].copy_(combine("seeds"))
        label="D_INIT" if all(prefill) else ("D_MIX" if any(prefill) else "D")
        shape=dict(req=[req for _,req in req_ids],tokens=spans,proposals=n*self.a.k,
                   stage=label,lanes=[m[1] for m in messages])
        submit=monotonic()
        self.host_marshal_s+=submit-begin
        with self.capture.range(label,shape) if self.capture else nullcontext():
            values=d.propose(batch,attn,slots,None if aux else combine("last_hidden_states"),
                             aux,*(combine(k) for k in ("sampled","rejected","last","next")),
                             self.temperature,self.seeds)
        result=monotonic()
        self.host_submit_s+=result-submit
        out=[encode(x) for x in values.split(counts)]
        done=monotonic()
        self.host_result_s+=done-result
        self.host_batch_s+=done-begin
        self.result_payload_bytes+=sum(len(frame[2]) for frame in out)
        self.calls += 1
        self.requests += n
        self.merged += int(len(messages) > 1)
        for m in messages:
            self.lane_batches[m[1]]=self.lane_batches.get(m[1],0)+1
        if self.calls in (1,64) or self.calls % 512 == 0 or self.merged == 1 and len(messages)>1:
            print(json.dumps(self.stats()|dict(event="draft_progress",
                             lanes=[m[1] for m in messages],native_batch=n)),flush=True)
        return out

    def stats(self):
        return dict(calls=self.calls,rows=self.requests,merged_batches=self.merged,
                    registered_lanes=sorted(self.registrations),lane_batches=self.lane_batches,
                    enqueue_wait_s=self.enqueue_wait_s,host_batch_s=self.host_batch_s,
                    host_marshal_s=self.host_marshal_s,host_proposer_call_s=self.host_submit_s,
                    host_result_s=self.host_result_s,cpu_payload_bytes=self.total_payload_bytes,
                    peer_payload_bytes=self.peer_bytes,result_payload_bytes=self.result_payload_bytes,
                    scope="Cumulative actor host wall. Includes warm-up and all cohorts for this server start.")


def serve(a):
    entries = Queue(maxsize=a.lanes*2)

    def receive(conn):
        with closing(conn):
            lane = None
            expected = 0
            try:
                while True:
                    msg = conn.recv()
                    if lane is None:
                        if msg==("stats",):
                            reply=Queue(maxsize=1)
                            entries.put((msg,reply,monotonic()))
                            conn.send(reply.get(timeout=15))
                            return
                        if msg[0] != "register":
                            raise ValueError("First frame must register a lane")
                        lane = msg[1]
                    elif msg[0]=="trace" and lane==0 and msg[1]==lane:
                        pass
                    elif msg[:3]!=("propose",lane,expected):
                        raise ValueError("Mismatched or stale Draft round")
                    reply = Queue(maxsize=1)
                    entries.put((msg,reply,monotonic()))
                    response = reply.get()
                    conn.send(response)
                    if response[0]=="error":
                        return
                    if response[0]=="tokens":
                        expected += 1
            except (EOFError, OSError, Empty):
                return

    def accept(listener):
        while True:
            conn = listener.accept()
            threading.Thread(target=receive,args=(conn,),daemon=True).start()

    actor = Actor(a)
    with Listener(a.socket, authkey=bytes.fromhex(os.environ["SD4_SHARED_KEY"])) as listener:
        threading.Thread(target=accept,args=(listener,),daemon=True).start()
        backlog = []
        with set_current_vllm_config(actor.config),torch.inference_mode():
            while True:
                msg,reply,ready = backlog.pop(0) if backlog else entries.get()
                waiting = [(msg,reply,ready)]
                try:
                    if msg[0]=="stats":
                        reply.put(("stats",actor.stats()))
                        continue
                    if msg[0] == "register":
                        actor.register(*msg[1:])
                        reply.put(("registered",msg[1]))
                        continue
                    if msg[0]=="trace":
                        if actor.capture is None:
                            raise RuntimeError("Shared Draft was not started with a CUPTI collector")
                        actor.capture.switch(msg[2])
                        reply.put(("traced",msg[2]))
                        continue
                    deadline = monotonic() + a.merge_us*1e-6
                    while len(waiting)<a.lanes:
                        try:
                            item = entries.get(timeout=max(0,deadline-monotonic()))
                        except Empty:
                            break
                        if item[0][0]!="propose":
                            backlog.append(item)
                        else:
                            waiting.append(item)
                    outputs=actor.propose([m for m,_,_ in waiting],[t for _,_,t in waiting])
                    for (m,r,_),out in zip(waiting,outputs,strict=True):
                        r.put(("tokens",m[2],out))
                except Exception as exc:
                    LOG.exception("Shared Draft rejected a batch")
                    for _,r,_ in waiting:
                        r.put(("error",str(exc)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("socket","rendezvous"):
        parser.add_argument("--"+opt,required=True)
    parser.add_argument("--method",choices=("dflash","eagle3"),required=True)
    parser.add_argument("--draft-graph",choices=("NONE","FULL_DECODE_ONLY"),default="NONE")
    for opt in ("k","context","batch","seqs","lanes","merge-us"):
        parser.add_argument("--"+opt,type=int,required=True)
    serve(parser.parse_args())
