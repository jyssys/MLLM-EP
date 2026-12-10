"""One Target with independent Native Draft caches and stable request affinity."""

from collections import Counter
from copy import copy
import logging
import os

import torch
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.v1.core.sched.scheduler import Scheduler as NativeScheduler
from vllm.v1.worker.gpu.attn_utils import (
    bind_kv_cache_to_layers,
    map_kv_caches_to_kernel_blocks,
)
from vllm.v1.worker.utils import allocate_kv_cache

from ..sd_pdv_phase2.placement import (
    PlacedDFlash,
    PlacedEagle,
    PlacedRunner,
    Worker as SplitWorker,
    split_cache_layout,
)
from ..sd_pdv_phase3.scheduler import with_readiness_gate

LOG=logging.getLogger(__name__)
OWNERS={}
SEED_PAGES={}


def devices():
    return [int(x) for x in os.environ["SD4_DRAFT_LOCAL"].split(",")]


class Scheduler(NativeScheduler):
    """Schedule a ready cohort without changing Native KV allocation or sampling."""

    _schedule_group=with_readiness_gate()

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.sd4_workers=len(devices())
        self.sd4_lane=0
        self.origins={int(port):i for i,port in enumerate(
            x for x in os.environ.get("SD4_PD_ORIGINS","").split(",") if x)}
        lane=os.environ.get("SD4_DIAGNOSTIC_LANE")
        self.diagnostic_lane=int(lane) if lane is not None else None
        if self.diagnostic_lane is not None and (
                self.origins or not 0<=self.diagnostic_lane<self.sd4_workers):
            raise ValueError("Single-lane diagnostics require a valid PV/D Draft lane.")
        # This is the same Native scheduling seam as in Phase III.
        self.sd3_backpressure=False

    def add_request(self,request):
        if (request.request_id in OWNERS or request.resumable or request.use_structured_output
                or request.sampling_params is None or request.sampling_params.temperature!=0):
            raise ValueError("Require a new unstructured Greedy request.")
        if self.origins:
            kv=request.kv_transfer_params or {}
            port=kv.get("remote_port")
            if port not in self.origins or not kv.get("do_remote_prefill"):
                raise ValueError("Each verification request must have a known NIXL prefill origin.")
            lane=self.origins[port]
            if lane:
                SEED_PAGES[request.request_id]=min(kv.get("remote_num_tokens") or 0,
                                                   request.num_prompt_tokens)
        elif self.diagnostic_lane is not None:
            lane=self.diagnostic_lane
        else:
            count=Counter(OWNERS.values())
            lane=min(range(self.sd4_workers),key=lambda i:count[i])
        OWNERS[request.request_id]=lane
        super().add_request(request)

    def sd3_allowed(self,request,waiting=False):
        return OWNERS[request.request_id]==self.sd4_lane

    def schedule(self,throttle_prefills=False):
        ready={OWNERS[r.request_id] for r in self.running}
        if len(self.running)<self.max_num_active_reqs:
            # Native async NIXL puts requests holding KV in a separate
            # queue. Excluding that queue can strand a completed load.
            for queue in (self.waiting,self.kv_holding_waiting):
                ready.update(OWNERS[r.request_id] for r in queue)
        previous=self.sd4_lane
        self.sd4_lane=next((i for i in ((previous+j)%self.sd4_workers
                                      for j in range(1,self.sd4_workers+1)) if i in ready),
                           previous)
        return self._schedule_group(throttle_prefills)

    def _free_request(self,request,*args,**kwargs):
        result=super()._free_request(request,*args,**kwargs)
        OWNERS.pop(request.request_id,None)
        SEED_PAGES.pop(request.request_id,None)
        return result


class MultiPlacement:
    """The primary proposer registers Native cache metadata. Each lane owns its cache."""

    def __init__(self,config,target,draft):
        super().__init__(config,target,draft)
        if config.kv_transfer_config is not None and not os.environ.get("SD4_PD_ORIGINS"):
            raise ValueError("Require a configured prefill origin for NIXL pools.")
        self.extra=[]
        self.calls=Counter()
        self.visited={}
        self.seed_bytes=0

    def load_model(self,target_model):
        config=self.vllm_config
        # The Target entries already exist. Do not copy the primary's Draft layers.
        target_context=dict(config.compilation_config.static_forward_context)
        super().load_model(target_model)
        for ordinal in devices()[1:]:
            dev=torch.device("cuda",ordinal)
            if not all(torch.cuda.can_device_access_peer(i,j) for i,j in
                       ((self.target.index,ordinal),(ordinal,self.target.index))):
                raise ValueError("All Drafts require peer access to the Target.")
            alt=copy(config)
            alt.compilation_config=copy(config.compilation_config)
            alt.compilation_config.static_forward_context=dict(target_context)
            if not os.environ.get("SD4_EXTRA_DRAFT_COMPILE_DIAGNOSTIC"):
                # A cached Inductor static launcher can retain a handle from
                # another CUDA ordinal. Keep the Native algorithm and graph;
                # skip Inductor on the secondary proposer in this control.
                alt.compilation_config.mode=CompilationMode.NONE
                LOG.warning("SD4 secondary Draft %s skips Inductor",dev)
            with set_current_vllm_config(alt):
                draft=self.native_class(alt,self.target,dev)
                draft.load_model(target_model)
            if draft.draft_attn_layer_names!=self.draft_attn_layer_names:
                raise RuntimeError("The Draft replicas have different logical KV layers.")
            self.extra.append(draft)

    def set_attn(self,*args,**kwargs):
        super().set_attn(*args,**kwargs)
        for draft in self.extra:
            with set_current_vllm_config(draft.vllm_config):
                draft.set_attn(*args,**kwargs)

    def init_cudagraph_manager(self,mode):
        if self.method=="eagle3" and os.environ.get("SD4_POOL_EAGLE_NO_DRAFT_GRAPH"):
            # Correctness control only: the Target graph stays at its registered mode.
            mode=CUDAGraphMode.NONE
            LOG.warning("SD4 EAGLE multiple-Draft correctness control: Draft graphs disabled")
        super().init_cudagraph_manager(mode)
        for draft in self.extra:
            with set_current_vllm_config(draft.vllm_config):
                draft.init_cudagraph_manager(mode)

    def capture(self):
        super().capture()
        for draft in self.extra:
            with set_current_vllm_config(draft.vllm_config):
                draft.capture()

    def propose(self,input_batch,*args,**kwargs):
        if (kwargs.get("dummy_run") or kwargs.get("is_profile") or
                (input_batch.req_ids and all(r.startswith("_warmup_")
                                             for r in input_batch.req_ids))):
            return super().propose(input_batch,*args,**kwargs)
        lanes={OWNERS[r] for r in input_batch.req_ids}
        if len(lanes)!=1:
            raise RuntimeError("A Target batch must use one registered Draft lane.")
        lane=lanes.pop()
        self.calls[lane]+=1
        self.visited.setdefault(lane,set()).update(input_batch.req_ids)
        if self.calls[lane] in (1,32) or self.calls[lane]%256==0:
            LOG.warning("SD4 draft lane=%d rounds=%d requests=%d",lane,self.calls[lane],
                        len(self.visited[lane]))
        if lane==0:
            return super().propose(input_batch,*args,**kwargs)
        draft=self.extra[lane-1]
        with set_current_vllm_config(draft.vllm_config):
            self.seed_remote_prefix(draft,input_batch)
            return draft.propose(input_batch,*args,**kwargs)

    def seed_remote_prefix(self,secondary,batch):
        # The NIXL consumer registers one canonical Draft cache. On the
        # secondary lane, copy only the prompt pages acquired by NIXL once.
        counts=[SEED_PAGES.pop(r,0) for r in batch.req_ids]
        if not any(counts):
            return
        block_lists={}
        for gid,bs in enumerate(self.target_blocks.block_sizes):
            table=self.target_blocks.input_block_tables[gid]
            all_pages=[table[i,:(n+bs-1)//bs] for i,n in enumerate(counts) if n]
            pages=torch.cat(all_pages).unique()
            block_lists[gid]=pages[pages!=0].long()
        owners={name:gid for gid,group in enumerate(self.kv_cache_config.kv_cache_groups)
                for name in group.layer_names}
        context=self.vllm_config.compilation_config.static_forward_context
        with secondary.draft_scope():
            for name,dst in secondary.sd4_manager_views.items():
                ids=block_lists[owners[name]]
                src=context[name].kv_cache
                if src.shape!=dst.shape:
                    raise RuntimeError("NIXL mirror requires native manager page geometry.")
                payload=src.index_select(0,ids.to(src.device))
                dst.index_copy_(0,ids.to(dst.device),payload.to(dst.device,non_blocking=True))
                self.seed_bytes+=payload.nbytes
        LOG.warning("SD4 NIXL seeded Draft lane=%s transferred_bytes_total=%d",
                    secondary.device,self.seed_bytes)


class MultiEagle(MultiPlacement,PlacedEagle):
    native_class=PlacedEagle


class MultiDFlash(MultiPlacement,PlacedDFlash):
    native_class=PlacedDFlash


class Runner(PlacedRunner):
    def __init__(self,config,target):
        super().__init__(config,target)
        original=self.speculator
        cls={PlacedEagle:MultiEagle,PlacedDFlash:MultiDFlash}[type(original)]
        self.speculator=cls(config,target,original.device)
        if os.environ.get("SD4_REMOTE_DRAFT_UNCOMPILED"):
            from .placed import keep_native_graph_without_inductor
            keep_native_graph_without_inductor(self.speculator)

    def initialize_kv_cache(self,config,*args,**kwargs):
        super().initialize_kv_cache(config,*args,**kwargs)
        draft=self.speculator
        _,right=split_cache_layout(config,draft.draft_attn_layer_names)
        lay=self.cache_config.get_resolved_kv_cache_layout()
        for secondary in draft.extra:
            with secondary.draft_scope(),set_current_vllm_config(secondary.vllm_config):
                local=allocate_kv_cache(right,secondary.device,lay,self.kernel_block_sizes)
                secondary.sd4_manager_views=local
                groups=(g for group in secondary.attn_groups for g in group)
                bind_kv_cache_to_layers(map_kv_caches_to_kernel_blocks(local,groups),
                                     secondary.vllm_config.compilation_config.static_forward_context,
                                     1,kv_cache_groups=config.kv_cache_groups)
                LOG.warning("SD4 separate KV device=%s bytes=%d blocks=%d",
                            secondary.device,right.kv_cache_tensors[0].size,config.num_blocks)


class Worker(SplitWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("Use V2 for the Multi-Draft worker.")
        return Runner(self.vllm_config,self.device)
