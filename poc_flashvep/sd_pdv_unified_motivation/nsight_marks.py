"""Emit the native stage marker schema without a second CUDA profiler."""

from contextlib import contextmanager
import os
from pathlib import Path
from time import monotonic_ns

import torch

from ..sd_pdv_motivation_discovery.stages import Worker as StageWorker
from ..sd_pdv_phase6.worker import ProtocolMixin
from ..sd_pdv_phase7.common import write
from ..sd_pdv_phase13.worker import Phase13


class NsightMarks:
    _nsight_armed=False

    def _nsight_pulse(self, force=False):
        now=monotonic_ns()
        if force or now-self._nsight_last_anchor_ns>=750_000_000:
            self._nsight_last_anchor_ns=now
            torch.cuda.nvtx.mark(f"SDUM_CLOCK {self._nsight_gpu} {now}")

    @contextmanager
    def _sdp_range(self,label):
        if not self._nsight_armed:
            with super()._sdp_range(label) as row:
                yield row
            return
        self._nsight_pulse()
        ident=len(self._nsight_ranges)+1
        row=dict(id=ident,label=label,start_ns=monotonic_ns(),
                 shape=self._sdp_shape if label.startswith("D") else None)
        self._nsight_ranges.append(row)
        torch.cuda.nvtx.range_push(f"SDUM_RANGE {self._nsight_gpu} {ident}")
        try:
            yield row
        finally:
            torch.cuda.nvtx.range_pop()
            row["end_ns"]=monotonic_ns()

    def profile(self,is_start=True,*args,**kwargs):
        if os.environ.get("SDUM_NSIGHT_PEER")!="1":
            return super().profile(is_start,*args,**kwargs)
        gpu=int(os.environ["SD6_PHYSICAL_GPU"])
        controller=os.environ.get("SD6_ROLE")!="p"
        if is_start:
            self._nsight_gpu=gpu
            self._nsight_ranges=[]
            self._nsight_last_anchor_ns=0
            if controller:
                torch.cuda.profiler.start()
            result=super().profile(True,*args,**kwargs)
            self._nsight_armed=self._sdp_trace=True
            self._nsight_pulse(True)
            return result
        if self._nsight_armed:
            self._nsight_pulse(True)
            self._sdp_trace=self._nsight_armed=False
            result=super().profile(False,*args,**kwargs)
            if controller:
                torch.cuda.profiler.stop()
            events=Path(os.environ["SD6_TRACE_PATH"])
            write(events.parent/f"nsight_marks_gpu{gpu}.json",dict(
                gpu=gpu,visible=os.environ["CUDA_VISIBLE_DEVICES"].split(","),ranges=self._nsight_ranges),compact=True)
            return result
        return super().profile(False,*args,**kwargs)


class NativeNsightEvents(NsightMarks,Phase13,ProtocolMixin,StageWorker):
    pass
