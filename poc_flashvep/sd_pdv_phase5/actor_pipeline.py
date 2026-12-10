"""Use ready Draft replies to schedule two independent Native Target batches."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace
import json
import logging
from multiprocessing.connection import Client
import os
from pathlib import Path
import socket
from time import monotonic
from types import SimpleNamespace

import torch
from vllm.distributed import get_tp_group
from vllm.v1.core.sched.scheduler import Scheduler as NativeScheduler
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker as NativeWorker

from ..sd_pdv_motivation_discovery.stages import Worker as StageWorker
from ..sd_pdv_phase2.trace import TraceMixin
from ..sd_pdv_phase3.scheduler import with_readiness_gate
from ..sd_pdv_phase4 import shared_draft
from .peer_control import Proxy as StagedProxy
from .weight_audit import WeightAudit


LOG = logging.getLogger(__name__)
SLOTS = 2
READY_TIMEOUT = 45.


class Outstanding:
    def __init__(self):
        self.groups = {}
        self.ids = set()

    def add(self, ids, when):
        group = frozenset(ids)
        if not group or len(group)!=len(ids) or self.ids & group or len(self.groups)>=SLOTS:
            raise RuntimeError("Duplicate or excess Draft batch.")
        self.groups[group] = when
        self.ids.update(group)

    def done(self, ids):
        group = frozenset(ids)
        if len(group)!=len(ids) or group not in self.groups:
            raise RuntimeError("Draft reply does not match one outstanding batch.")
        self.ids.difference_update(group)
        return self.groups.pop(group)


class Scheduler(NativeScheduler):
    _schedule_ready = with_readiness_gate()

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ready_path = os.environ["SD5_DV_READY_SOCKET"]
        self.ready_sock = socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.ready_sock.bind(self.ready_path)
        self.ready_sock.setblocking(False)
        self.outstanding = Outstanding()
        self.retired = {}
        self.cohort,self.arrival = {},{}
        self.counts = [0,0]
        self.turn = 0
        self.selected = None
        self.policy = os.environ.get("SD5_DV_POLICY","fixed")
        if self.policy not in ("fixed","ready","balanced"):
            raise ValueError("Unknown shared actor pipeline policy.")
        self.prefer = None
        self.streak = 0
        self.sd3_backpressure = False
        self.steps = self.overlappable_steps = self.replies = self.idle_checks = 0
        self.idle_wait_s=0.
        self.idle_wakeups=0
        if os.environ.get("SD5_ACTOR_WAKEUP")=="1":
            from .ready_wait import install
            install()

    def add_request(self,request):
        params = request.sampling_params
        if params is None or params.temperature!=0 or request.resumable or request.use_structured_output:
            raise ValueError("The pipeline supports non-resumable text Greedy only.")
        idx = min((0,1),key=self.counts.__getitem__)
        self.cohort[request.request_id] = idx
        self.counts[idx] += 1
        self.arrival[request.request_id] = monotonic()
        super().add_request(request)

    def _receive(self):
        while True:
            try:
                record = json.loads(self.ready_sock.recv(65535))
            except BlockingIOError:
                break
            ids = record["ids"]
            self.outstanding.done(ids)
            if "error" in record:
                raise RuntimeError("External Draft failed: " + record["error"])
            self.replies += 1
            for rid,tokens in zip(ids,record["tokens"],strict=True):
                if not tokens or any(type(n) is not int or n < 0 for n in tokens):
                    raise ValueError("Invalid Native Draft token row.")
                blocks = self.retired.pop(rid,None)
                if blocks:
                    self.kv_cache_manager.block_pool.free_blocks(blocks[::-1])
                request = self.requests.get(rid)
                if request is not None and not request.is_prefill_chunk:
                    request.spec_token_ids = tokens
        if self.outstanding.groups and (
                monotonic()-min(self.outstanding.groups.values())>READY_TIMEOUT):
            raise TimeoutError("An external Draft reply did not arrive.")

    @staticmethod
    def is_prefill(request):
        return request.is_prefill_chunk or request.num_computed_tokens < request.num_prompt_tokens

    def sd3_allowed(self,request,waiting=False):
        rid = request.request_id
        if rid in self.outstanding.ids:
            return False
        if self.selected is not None and self.cohort[rid] != self.selected:
            return False
        if self.prefer=="V":
            return not waiting and bool(request.spec_token_ids)
        if self.prefer=="P":
            return waiting or self.is_prefill(request)
        return True

    def schedule(self,throttle_prefills=False):
        self._receive()
        self.sd3_backpressure = len(self.outstanding.groups)>=SLOTS
        self.selected = self.prefer = None
        ready = [r for r in self.running if r.request_id not in self.outstanding.ids]
        admitted_wait = list(self.waiting) if len(self.running)<self.max_num_active_reqs else []
        if self.policy=="fixed":
            eligible = {self.cohort[r.request_id] for r in ready+admitted_wait}
            if eligible:
                self.selected = self.turn if self.turn in eligible else 1-self.turn
        elif self.policy=="balanced" and self.streak<3:
            prefill = [r for r in ready if self.is_prefill(r)]+admitted_wait
            if prefill and any(r.spec_token_ids for r in ready):
                oldest = min(self.arrival[r.request_id] for r in prefill)
                self.prefer = "P" if monotonic()-oldest>.1 else "V"
        output = self._schedule_ready(throttle_prefills)
        if output.total_num_scheduled_tokens:
            self.steps += 1
            self.overlappable_steps += int(bool(self.outstanding.groups))
            self.outstanding.add(tuple(output.num_scheduled_tokens),monotonic())
            self.streak = self.streak+1 if self.prefer else 0
            if self.selected is not None:
                self.turn=1-self.selected
            if self.steps in (64,256) or self.steps % 1024 == 0:
                self._log()
        elif self.outstanding.groups:
            self.idle_checks += 1
        if not output.total_num_scheduled_tokens and not self.sd3_backpressure:
            if self.prefer is not None:
                self.streak = 3
            if self.selected is not None:
                self.turn = 1-self.selected
        return output

    def update_draft_token_ids(self, draft_token_ids):
        # Native worker placeholders are never used. The coordinator accepts
        # only real token rows from the owning Draft transaction.
        del draft_token_ids

    def _request_blocks_can_be_freed(self,request):
        return (request.request_id not in self.outstanding.ids
                and super()._request_blocks_can_be_freed(request))

    def _free_request_blocks(self,request):
        if request.request_id in self.outstanding.ids:
            self.retired[request.request_id] = self.kv_cache_manager.pop_blocks_for_free(request)
        else:
            super()._free_request_blocks(request)

    def _free_request(self,request,*args,**kwargs):
        rid=request.request_id
        idx=self.cohort.pop(rid,None)
        self.arrival.pop(rid,None)
        if idx is not None:
            self.counts[idx]-=1
        return super()._free_request(request,*args,**kwargs)

    def has_requests(self):
        return super().has_requests() or bool(self.outstanding.groups)

    def _log(self):
        LOG.warning("SD5 shared coordinator steps=%d while_other_batch_pending=%d replies=%d "
                    "empty_poll_checks=%d idle_wait_s=%.6f ready_wakeups=%d",
                    self.steps,self.overlappable_steps,self.replies,self.idle_checks,
                    self.idle_wait_s,self.idle_wakeups)

    def shutdown(self):
        self._log()
        self.ready_sock.close()
        Path(self.ready_path).unlink(missing_ok=True)
        return super().shutdown()


class Proxy(StagedProxy):
    def __init__(self,config,device):
        super().__init__(config,device)
        self.group = get_tp_group()
        self.leader = self.group.rank_in_group==0
        self.ready_path = os.environ["SD5_DV_READY_SOCKET"]
        self.coordinator_ready = False
        self.cpu_reply = self._cpu_reply is not None
        self.send_timeout = 10.
        self.transfer = torch.cuda.Stream(device)
        self.executor = ThreadPoolExecutor(1,thread_name_prefix="sd5-external") if self.leader else None
        self.futures = []

    def online(self):
        # V2 warms its real sampling kernels before EngineCore constructs
        # the scheduler. Those synthetic steps have no outstanding ticket.
        if not self.coordinator_ready:
            self.coordinator_ready = Path(self.ready_path).is_socket()
        return self.coordinator_ready

    def configure(self,blocks,count):
        if self.leader:
            super().configure(blocks,count)
            self.live_blocks=blocks

    @torch.inference_mode()
    def work(self,ready,batch,pages,inputs,kwargs):
        try:
            with torch.cuda.device(self.device),torch.cuda.stream(self.transfer):
                self.transfer.wait_event(ready)
                old_blocks=self.blocks
                self.blocks=SimpleNamespace(input_block_tables=(pages,))
                try:
                    reply = super().propose(batch,None,None,*inputs,cpu_reply=self.cpu_reply,**kwargs)
                    if self.cpu_reply and reply.device.type!="cpu":
                        raise RuntimeError("The scheduler reply unexpectedly left the host.")
                    tokens = reply.cpu().tolist()
                finally:
                    self.blocks=old_blocks
            packet = dict(ids=batch.req_ids,tokens=tokens)
        except Exception as exc:
            packet = dict(ids=batch.req_ids,error=f"{type(exc).__name__}: {exc}")
        with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sender:
            sender.settimeout(self.send_timeout)
            sender.sendto(json.dumps(packet,separators=(",",":")).encode(),self.ready_path)

    def propose(self,input_batch,attn_metadata,slot_mappings,last_hidden_states,
                aux_hidden_states,num_sampled,num_rejected,last_sampled,next_prefill_tokens,
                temperature,seeds,**kwargs):
        del attn_metadata,slot_mappings
        batch = input_batch
        placeholder = torch.full((batch.num_reqs,self.k),-1,dtype=torch.int64,device=self.device)
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return placeholder
        values=(last_hidden_states,aux_hidden_states,num_sampled,num_rejected,
                last_sampled,next_prefill_tokens,temperature,seeds)
        if not self.online():
            tokens=(super().propose(batch,None,None,*values,**kwargs).to(torch.int64).contiguous()
                    if self.leader else placeholder)
            return self.group.broadcast(tokens,src=0) if self.group.world_size>1 else tokens
        if not self.leader:
            return placeholder
        self.futures = [f for f in self.futures if not (f.done() and f.result() is None)]
        snapshot = replace(batch,req_ids=list(batch.req_ids),
                           input_ids=batch.input_ids.clone(),positions=batch.positions.clone(),
                           seq_lens=batch.seq_lens.clone(),idx_mapping=batch.idx_mapping.clone(),
                           seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound.clone(),
                           num_scheduled_tokens=batch.num_scheduled_tokens.copy(),
                           is_prefilling_np=batch.is_prefilling_np.copy())
        pages=self.live_blocks.input_block_tables[0][:batch.num_reqs].clone()
        aux=[v.clone() for v in aux_hidden_states] if aux_hidden_states else None
        hidden=None if aux else last_hidden_states.clone()
        values = (hidden,aux,num_sampled.clone(),num_rejected.clone(),last_sampled.clone(),
                  next_prefill_tokens.clone(),temperature.clone(),seeds.clone())
        ready=torch.cuda.current_stream(self.device).record_event()
        self.futures.append(self.executor.submit(self.work,ready,snapshot,pages,values,kwargs))
        return placeholder


class Runner(shared_draft.Runner):
    def __init__(self,config,device):
        GPUModelRunner.__init__(self,config,device)
        self.speculator=Proxy(config,device)

    def prepare_inputs(self,scheduler_output,*args,**kwargs):
        specs=scheduler_output.scheduled_spec_decode_tokens
        if specs and self.speculator.online():
            width=self.speculator.k
            ids=[self.req_states.req_id_to_index[rid] for rid in specs]
            if any(len(x)>width for x in specs.values()):
                raise ValueError("Too many verified slots for the registered K.")
            buffer=self.req_states.draft_tokens
            data=[list(row)+[-1]*(width-len(row)) for row in specs.values()]
            indices=torch.tensor(ids,dtype=torch.int64,pin_memory=True).to(self.device,non_blocking=True)
            rows=torch.tensor(data,dtype=buffer.dtype,pin_memory=True).to(self.device,non_blocking=True)
            buffer.index_copy_(0,indices,rows)
        return super().prepare_inputs(scheduler_output,*args,**kwargs)

    def take_draft_token_ids(self):
        return None if self.speculator.online() else super().take_draft_token_ids()


class Worker(WeightAudit,NativeWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("Use Native V2 for TP/shared Draft overlap.")
        return Runner(self.vllm_config,self.device)

    def shutdown(self):
        runner=getattr(self,"model_runner",None)
        if runner is not None and isinstance(runner.speculator,Proxy) and runner.speculator.leader:
            runner.speculator.executor.shutdown(wait=True)
        return super().shutdown()


class ProfiledWorker(TraceMixin,StageWorker,Worker):
    def initialize_from_config(self,config):
        devices=os.environ.get("SD5_TP_DEVICE_IDS","").split(",")
        if devices==[""]:
            return super().initialize_from_config(config)
        path=Path(os.environ["SD_PDV_ACTIVITY_OUT"])
        gpu=devices[get_tp_group().rank_in_group]
        os.environ["SD_PDV_ACTIVITY_OUT"]=str(path.with_name("gpu"+gpu))
        # A TP process executes on one Target rank. Do not visit the other
        # ranks' devices just to populate a CUPTI device map.
        StageWorker.initialize_from_config(self,config)
        lib=ctypes.CDLL(os.environ["SD_PDV_CUPTI"])
        lib.sd_mark.argtypes=[ctypes.c_uint64]
        lib.sd_stop.argtypes=[ctypes.c_char_p]
        lib.sd_timestamp.restype=ctypes.c_uint64
        if lib.sd_prepare():
            raise RuntimeError("Could not prepare the TP rank collector.")
        with torch.cuda.device(self.device):
            device=lib.sd_context_device_id()
        if device<0:
            raise RuntimeError("Could not resolve the executing Target rank's CUPTI device.")
        self._prepared_trace=lib
        self._sd2_pending_capture=None
        self._capture_mapping={device:os.environ["CUDA_VISIBLE_DEVICES"].split(",")[self.device.index]}

    def profile(self,is_start=True,*args,**kwargs):
        proxy=self.model_runner.speculator
        if proxy.leader and proxy.lane==0:
            action="start" if is_start else ("mark_end" if self._sdp_trace else "flush")
            # Never consume a proposal reply on the worker's data connection.
            with Client(os.environ["SD4_SHARED_SOCKET"],
                        authkey=bytes.fromhex(os.environ["SD4_SHARED_KEY"])) as conn:
                conn.send(("trace_control",0,action))
                if not conn.poll(90) or conn.recv()!=("traced",action):
                    raise RuntimeError("The separate Draft trace control did not complete.")
        return super().profile(is_start,*args,**kwargs)
