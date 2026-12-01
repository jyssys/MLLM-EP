"""References for generic prefill chunking and replica placement."""

import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from ..pd_sd_composability_discovery.engine_observer import Observation


class AdaptivePrefill:
    """Keep the full cap for prefill-only work and budget mixed rows separately."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixed_cap = int(os.environ["COEXEC_MIXED_CAP"])
        if not 0 < self.mixed_cap <= self.max_num_scheduled_tokens:
            raise ValueError("The mixed prefill cap must fit the target budget")

    def schedule(self, throttle_prefills=False):
        decoders = [request for request in self.running
                    if request.num_computed_tokens >= request.num_prompt_tokens]
        prefill_ready = len(decoders) < len(self.running) or bool(self.waiting)
        if not decoders or not prefill_ready:
            return super().schedule(throttle_prefills)
        decode_work = sum(max(0, req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens)
                          for req in decoders)
        # Preserve FCFS within each phase. Running prefills cannot exhaust the
        # mixed step before an already admitted decode reaches the scheduler.
        self.running.sort(key=lambda req: req.num_computed_tokens < req.num_prompt_tokens)
        original_limit = self.max_num_scheduled_tokens
        self.max_num_scheduled_tokens = min(original_limit, self.mixed_cap + decode_work)
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = original_limit


class ChunkedSync(Observation, AdaptivePrefill, Scheduler):
    pass


class ChunkedAsync(Observation, AdaptivePrefill, AsyncScheduler):
    pass


class AdaptiveChunkScheduler:
    def __new__(cls, vllm_config, *args, **kwargs):
        scheduler = ChunkedAsync if vllm_config.scheduler_config.async_scheduling else ChunkedSync
        return scheduler(vllm_config, *args, **kwargs)
