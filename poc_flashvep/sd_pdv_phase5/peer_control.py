"""Keep Draft features and batch control tensors on peer GPUs."""

from inspect import getsource
import os
from textwrap import dedent
from time import monotonic

import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker as NativeWorker

from ..sd_pdv_phase4 import shared_draft as base


def layout(values):
    end,header=0,[]
    for name,value in values.items():
        offset=(end+15)&~15
        size=value.nbytes
        header.append((name,str(value.dtype).split(".")[-1],tuple(value.shape),offset,size))
        end=offset+size
    return header,end


def views(raw,header,extent):
    if not 0<extent<=raw.numel():
        raise ValueError("Invalid shared control size.")
    result={}
    for name,dtype,shape,offset,size in header:
        if name in result or offset<0 or size<0 or offset+size>extent or offset%16:
            raise ValueError("Invalid shared control geometry.")
        result[name]=raw[offset:offset+size].view(getattr(torch,dtype)).view(shape)
    return result


def read_control(actor,lane,frame,extent):
    handle,header=frame
    key=(lane,"__control__")
    if handle is not None:
        if key in actor.peer_features:
            raise ValueError("A lane cannot replace its live control buffer.")
        actor.peer_features[key]=base.open_ipc(handle,lane+1)
    source=actor.peer_features[key]
    if not 0<extent<=source.numel():
        raise ValueError("The control payload exceeded its registered extent.")
    actor.peer_bytes+=extent
    return views(source[:extent].to(actor.device,non_blocking=True),header,extent)


def packed_cpu_reply():
    """Keep a scheduler-only reply on the host after the actor encodes it."""
    source=dedent(getsource(base.Proxy.propose))
    old="out = decode(reply[2], self.device)"
    warmup="return torch.zeros((n, self.k), dtype=torch.int64, device=self.device)"
    if source.count(old)!=1 or source.count(warmup)!=1:
        raise RuntimeError("The pinned Draft reply boundary changed.")
    scope=vars(base).copy()
    source=source.replace(old,'out = decode(reply[2], "cpu")')
    source=source.replace(warmup,warmup.replace("self.device",'"cpu"'))
    exec(compile(source,"<phase5-packed-cpu-reply>","exec"),scope)
    return scope["propose"]


class Proxy(base.Proxy):
    def __init__(self,config,device):
        super().__init__(config,device)
        self.peer_control = os.environ.get("SD5_PEER_CONTROL")=="1"
        if self.peer_control and (self.transport!="mapped_host" or self.control!="packed"):
            raise ValueError("Peer control uses the mapped feature contract.")
        self.control_buffer=None
        self.ready_event=None
        self.event_wait_s=0.
        self._cpu_reply=packed_cpu_reply() if os.environ.get("SD5_ACTOR_CPU_REPLY")=="1" else None

    def propose(self,input_batch,attn_metadata,slot_mappings,last_hidden_states,
                aux_hidden_states,num_sampled,num_rejected,last_sampled,next_prefill_tokens,
                temperature,seeds,*,cpu_reply=False,**kwargs):
        batch=input_batch
        if (not self.peer_control or kwargs.get("dummy_run") or kwargs.get("is_profile") or
                all(r.startswith("_warmup_") for r in batch.req_ids)):
            args=(batch,attn_metadata,slot_mappings,last_hidden_states,aux_hidden_states,num_sampled,
                  num_rejected,last_sampled,next_prefill_tokens,temperature,seeds)
            if cpu_reply:
                if self._cpu_reply is None:
                    raise RuntimeError("The host reply control is not enabled.")
                return self._cpu_reply(self,*args,**kwargs)
            return super().propose(*args,**kwargs)
        if kwargs.get("mm_inputs") is not None:
            raise ValueError("Peer control supports text only.")
        started=monotonic()
        n,t=batch.num_reqs,batch.num_tokens
        idx=batch.idx_mapping[:n]
        values={key:getattr(batch,key)[:t] for key in ("input_ids","positions")}
        values.update(seq_lens=batch.seq_lens[:n],sampled=num_sampled[:n],rejected=num_rejected[:n],
                      last=last_sampled[idx],next=next_prefill_tokens[:,idx],
                      temp=temperature[idx],seeds=seeds[idx],
                      pages=self.blocks.input_block_tables[0][:n])
        header,extent=layout(values)
        new_buffer=self.control_buffer is None
        if new_buffer:
            self.control_buffer=torch.empty(max(4<<20,extent),dtype=torch.uint8,device=self.device)
            self.ready_event=torch.cuda.Event()
        mapped=views(self.control_buffer,header,extent)
        frames,new_features={},{}
        sources=list(values.values())
        destinations=list(mapped.values())
        aux_count=len(aux_hidden_states or ())
        features=({f"aux{i}":x[:t] for i,x in enumerate(aux_hidden_states)}
                  if aux_count else {"last_hidden_states":last_hidden_states[:t]})
        for name,feature in features.items():
            if name not in self.feature_buffers:
                buffer=torch.empty((self.capacity,*feature.shape[1:]),
                                   dtype=feature.dtype,device=self.device)
                self.feature_buffers[name]=new_features[name]=buffer
            destinations.append(self.feature_buffers[name][:t])
            sources.append(feature)
        torch._foreach_copy_(destinations,sources,non_blocking=True)
        self.ready_event.record()
        # Wait for the specific staged tensors, not the whole device.
        wait_started=monotonic()
        self.ready_event.synchronize()
        self.event_wait_s+=monotonic()-wait_started
        for name,feature in features.items():
            handle=base.encode_ipc(new_features[name]) if name in new_features else None
            frames[name]=("mapped_host",(handle,t),feature.nbytes)
        control=base.encode_ipc(self.control_buffer) if new_buffer else None
        frames["__control__"]=("packed_peer",(control,header),extent)
        self.conn.send(("propose",self.lane,self.tick,batch.req_ids[:n],
                        batch.num_scheduled_tokens[:n].tolist(),
                        batch.seq_lens_cpu_upper_bound[:n].tolist(),
                        batch.is_prefilling_np[:n].tolist(),aux_count,frames))
        if not self.conn.poll(120):
            raise TimeoutError("Shared Draft did not retire the peer-control round.")
        reply=self.conn.recv()
        if reply[:2]!=("tokens",self.tick):
            raise RuntimeError(f"Invalid peer-control reply: {reply[:2]!r}")
        tokens=base.decode(reply[2],"cpu" if cpu_reply else self.device)
        if tokens.shape!=(n,self.k):
            raise ValueError("Unexpected Draft proposal shape.")
        self.tick+=1
        self.bytes+=len(reply[2][-1])
        self.peer_bytes+=sum(frame[-1] for frame in frames.values())
        self.wait+=monotonic()-started
        if self.tick in (1,64) or self.tick%512==0:
            base.LOG.warning("SD5 peer control lane=%d batches=%d reply_bytes=%d "
                             "peer_bytes=%d wait_s=%.6f sender_event_wait_s=%.6f",
                             self.lane,self.tick,self.bytes,self.peer_bytes,self.wait,self.event_wait_s)
        return tokens


class Runner(base.Runner):
    def __init__(self,config,device):
        GPUModelRunner.__init__(self,config,device)
        self.speculator=Proxy(config,device)


class Worker(NativeWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("Peer control requires Native V2.")
        return Runner(self.vllm_config,self.device)
