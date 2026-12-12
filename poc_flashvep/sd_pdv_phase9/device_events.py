"""Sample CUDA stream elapsed intervals without a device synchronization."""

from collections import deque
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch
from vllm.v1.worker.gpu_worker import Worker

from ..sd_pdv_phase4.shared_draft import Worker as SharedWorker
from .telemetry import batch_key, selected


class Observe:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sd9_stride = int(os.environ["SD9_CUDA_SAMPLE"])
        self.sd9_pending = deque()
        self.sd9_count = 0
        self.sd9_stream = Path(os.environ["SD9_CUDA_TRACE"]).open("x", buffering=65536)
        self.sd9_stream.write(json.dumps(dict(event="metadata", device=os.environ["SD9_GPU"],
            role=os.environ["SD9_ROLE"], stride=self.sd9_stride, pid=os.getpid(),
            scope="CUDA stream span around execute_model. Not a kernel sum."))+"\n")
        self.sd9_stream.flush()

    def _sd9_read(self):
        while self.sd9_pending:
            key, lo, hi, start, stop, n = self.sd9_pending[0]
            if not hi.query() or not lo.query():
                break
            self.sd9_pending.popleft()
            self.sd9_stream.write(json.dumps(dict(event="forward", key=key, ns_submit=start,
                ns_return=stop, rows=n, elapsed_cuda_ms=lo.elapsed_time(hi)))+"\n")
            self.sd9_count += 1
            if self.sd9_count % 8 == 0:
                self.sd9_stream.flush()

    def execute_model(self, scheduler_output):
        if not scheduler_output.total_num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        key = batch_key(scheduler_output)
        if self.sd9_pending:
            self._sd9_read()
        if not selected(key, self.sd9_stride):
            return super().execute_model(scheduler_output)
        if len(self.sd9_pending) >= 128:
            return super().execute_model(scheduler_output)
        lo, hi = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        stream = torch.cuda.current_stream(self.device)
        start = monotonic_ns()
        lo.record(stream)
        result = super().execute_model(scheduler_output)
        hi.record(stream)
        stop = monotonic_ns()
        self.sd9_pending.append((key, lo, hi, start, stop, scheduler_output.total_num_scheduled_tokens))
        return result


class Native(Observe, Worker):
    pass


class Shared(Observe, SharedWorker):
    pass
