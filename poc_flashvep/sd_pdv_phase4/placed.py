"""Optional fallback for remote Draft compilation on distinct CUDA devices."""

from copy import copy
from functools import wraps

from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationMode

from ..sd_pdv_phase2.placement import PlacedRunner, Worker as PhaseIIWorker


def keep_native_graph_without_inductor(draft):
    cfg=copy(draft.vllm_config)
    cfg.compilation_config=copy(cfg.compilation_config)
    # Retain the shared layer registry so the Native KV allocator still
    # sees both halves. The Target compilation configuration stays intact.
    cfg.compilation_config.mode=CompilationMode.NONE
    draft.vllm_config=cfg
    loader=draft.load_model

    @wraps(loader)
    def load(target_model):
        with set_current_vllm_config(cfg):
            return loader(target_model)

    draft.load_model=load


class Runner(PlacedRunner):
    def __init__(self, config, target):
        super().__init__(config,target)
        keep_native_graph_without_inductor(self.speculator)


class Worker(PhaseIIWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("The remote compilation fallback requires V2")
        return Runner(self.vllm_config,self.device)
