"""Mark existing Native V2 calls. Do not change CUDA launch or scheduling order."""

from contextlib import contextmanager
import ctypes
from functools import wraps
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch
from vllm.v1.worker.gpu_worker import Worker as NativeWorker


def batch_shape(batch, scheduler):
    prefill = [bool(v) for v in batch.is_prefilling_np]
    scheduled = scheduler.scheduled_spec_decode_tokens
    drafts = [len(scheduled.get(req, ())) for req in batch.req_ids]
    verify = [not p and d > 0 for p, d in zip(prefill, drafts)]
    other = [not p and d == 0 for p, d in zip(prefill, drafts)]
    phases = set(k for k, vals in (("P", prefill), ("V", verify), ("AR", other)) if any(vals))
    stage = next(iter(phases)) if len(phases) == 1 else "MIX"
    return dict(stage=stage, req=list(batch.req_ids), counts=[sum(prefill), sum(verify), sum(other)],
                tokens=[int(t) for t in batch.num_scheduled_tokens], proposals=sum(drafts))


class Worker(NativeWorker):
    _sdp_trace = False
    _sdp_activity = None
    _sdp_target = None
    _sdp_shape = None

    @contextmanager
    def _sdp_range(self, label):
        if self._sdp_activity is None:
            with torch.cuda.nvtx.range("SD." + label):
                yield None
            return
        ident = len(self._sdp_ranges) + 1
        row = dict(id=ident, label=label, start_ns=monotonic_ns(),
                   shape=self._sdp_shape if label.startswith("D") else None)
        self._sdp_ranges.append(row)
        if self._sdp_activity.sd_mark(ident):
            raise RuntimeError("CUPTI external mark failed")
        try:
            yield row
        finally:
            row["end_ns"] = monotonic_ns()
            if self._sdp_activity.sd_pop():
                raise RuntimeError("CUPTI external mark pop failed")

    def profile(self, is_start=True, *args, **kwargs):
        if "SD_PDV_CUPTI" in os.environ:
            if is_start:
                lib = ctypes.CDLL(os.environ["SD_PDV_CUPTI"])
                lib.sd_mark.argtypes = [ctypes.c_uint64]
                lib.sd_stop.argtypes = [ctypes.c_char_p]
                lib.sd_timestamp.restype = ctypes.c_uint64
                torch.cuda.synchronize()
                status = lib.sd_start()
                if status:
                    raise RuntimeError(f"CUPTI activity unavailable: {status}")
                self._sdp_activity = lib
                self._sdp_ranges = []
                self._sdp_clock = [lib.sd_timestamp(), monotonic_ns()]
                self._sdp_trace = True
                return
            self._sdp_trace = False
            if self._sdp_activity is not None:
                torch.cuda.synchronize()
                out = Path(os.environ["SD_PDV_ACTIVITY_OUT"])
                end = [self._sdp_activity.sd_timestamp(), monotonic_ns()]
                status = self._sdp_activity.sd_stop(os.fsencode(out.with_suffix(".csv")))
                with out.with_suffix(".ranges.json").open("x") as stream:
                    json.dump(dict(clock_start=self._sdp_clock, clock_end=end, status=status,
                                   ranges=self._sdp_ranges), stream, separators=(",", ":"))
                if status:
                    raise RuntimeError(f"CUPTI activity output error: {status}")
            return
        if not is_start:
            self._sdp_trace = False
            torch.cuda.nvtx.mark("SD.CLOCK " + str(monotonic_ns()))
        answer = super().profile(is_start, *args, **kwargs)
        if is_start:
            self._sdp_trace = True
            torch.cuda.nvtx.mark("SD.CLOCK " + str(monotonic_ns()))
        return answer

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        if not self.use_v2_model_runner:
            raise RuntimeError("SD stage ranges require the V2 model runner")
        r = self.model_runner

        def annotate(owner, method, label):
            if getattr(owner, method, None) is None:
                return
            old = getattr(owner, method)

            @wraps(old)
            def logged(*args, **kwargs):
                if not self._sdp_trace:
                    return old(*args, **kwargs)
                with self._sdp_range(label) as row:
                    if label == "TARGET":
                        self._sdp_target = row
                    try:
                        return old(*args, **kwargs)
                    finally:
                        if label == "TARGET":
                            self._sdp_target = None

            setattr(owner, method, logged)

        gather = r.gather_batch_req_state

        @wraps(gather)
        def shape(scheduler, dummy_run):
            batch, count = gather(scheduler, dummy_run)
            if self._sdp_trace and batch is not None:
                descriptor = batch_shape(batch, scheduler)
                self._sdp_has_prefill = descriptor["counts"][0] > 0
                self._sdp_all_prefill = descriptor["counts"][0] == len(descriptor["req"])
                self._sdp_shape = descriptor
                if self._sdp_target is not None:
                    self._sdp_target["shape"] = descriptor
                elif self._sdp_activity is None:
                    torch.cuda.nvtx.mark("SD.SHAPE " + json.dumps(descriptor, separators=(",", ":")))
            return batch, count

        r.gather_batch_req_state = shape
        annotate(r, "execute_model", "TARGET")
        annotate(r, "sample_tokens", "RUNTIME_OTHER")
        annotate(r, "prepare_inputs", "SCHED_INPUT")
        annotate(r, "sample", "SAMPLE")
        annotate(r, "postprocess_sampled", "POSTPROCESS")
        annotate(r.speculator, "observe_verification", "ROLLBACK")
        annotate(r.speculator, "_precompute_context_kv", "D_FEATURE")
        annotate(r.speculator, "prepare_context_anchor", "D_FEATURE")
        annotate(r.kv_connector, "pre_forward", "KV")
        annotate(r.kv_connector, "finish_forward", "KV")
        annotate(r.kv_connector, "post_forward", "KV")
        annotate(r.kv_connector, "no_forward", "KV")

        if r.speculator is not None:
            proposer = r.speculator.propose

            @wraps(proposer)
            def draft(*args, **kwargs):
                if not self._sdp_trace:
                    return proposer(*args, **kwargs)
                # A proposal after a batch of all-prefill requests can include
                # draft initialization. Do not count it as steady-state D.
                label = ("D_INIT" if self._sdp_all_prefill else
                         "D_MIX" if self._sdp_has_prefill else "D")
                with self._sdp_range(label):
                    return proposer(*args, **kwargs)

            r.speculator.propose = draft

    _sdp_all_prefill = False
    _sdp_has_prefill = False
