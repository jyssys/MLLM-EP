"""Freeze attribution at the registered boundary; flush CUPTI after drain."""

import os
from time import monotonic_ns

from ..sd_pdv_phase2 import trace
from ..sd_pdv_motivation_discovery.stages import Worker as NativeStageWorker


class DeferStop:
    def profile(self,is_start=True,*args,**kwargs):
        if (not is_start and self._sdp_trace and
                os.environ.get("SD4_DEFER_CUPTI_STOP")):
            self._sdp_trace=False
            self._sd2_pending_capture=[self._prepared_trace.sd_timestamp(),monotonic_ns()]
            self._sdp_activity=None
            return
        return super().profile(is_start,*args,**kwargs)


class Worker(DeferStop,trace.Worker):
    pass


class PlacedWorker(DeferStop,trace.PlacedWorker):
    pass


class DeferredNsightWorker(NativeStageWorker):
    """Close the NVTX observation interval before draining the CUDA profiler."""

    _sd4_flush_pending=False

    def profile(self,is_start=True,*args,**kwargs):
        if is_start:
            self._sd4_flush_pending=False
            return super().profile(True,*args,**kwargs)
        if self._sdp_trace:
            import torch
            self._sdp_trace=False
            self._sd4_flush_pending=True
            torch.cuda.nvtx.mark("SD.CLOCK "+str(monotonic_ns()))
            return
        if self._sd4_flush_pending:
            self._sd4_flush_pending=False
            # Stop the underlying profiler, without producing a third clock mark.
            return super(NativeStageWorker,self).profile(False,*args,**kwargs)
