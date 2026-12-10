"""One external Native Draft lane for a tensor-parallel Target group."""

from vllm.distributed import get_tp_group
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker as NativeWorker
import torch

from ..sd_pdv_phase4 import shared_draft
from .peer_control import Proxy as StagedProxy
from .weight_audit import WeightAudit


class Proxy(StagedProxy):
    def __init__(self, config, device):
        super().__init__(config,device)
        self.group = get_tp_group()
        self.leader = self.group.rank_in_group == 0
        if self.group.world_size not in (2,4):
            raise ValueError("Use a two- or four-rank Native Target TP group.")

    def configure(self, blocks, count):
        if self.leader:
            super().configure(blocks,count)

    def propose(self, input_batch, *args, **kwargs):
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return torch.zeros(
                (input_batch.num_reqs,self.k),dtype=torch.int64,device=self.device)
        if self.leader:
            tokens = super().propose(input_batch,*args,**kwargs).to(torch.int64).contiguous()
        else:
            tokens = torch.empty(
                (input_batch.num_reqs,self.k),dtype=torch.int64,device=self.device)
        # Every Target rank enters the same native propose step. The peer
        # receives just the K tokens. Only the leader sends Target features.
        return self.group.broadcast(tokens,src=0)


class Runner(shared_draft.Runner):
    def __init__(self, config, device):
        GPUModelRunner.__init__(self,config,device)
        self.speculator = Proxy(config,device)


class Worker(WeightAudit,NativeWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("TP external Draft requires Native V2.")
        return Runner(self.vllm_config,self.device)
