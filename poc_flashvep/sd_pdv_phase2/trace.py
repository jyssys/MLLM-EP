"""Prepare the scoped CUPTI subscriber before timed Native requests."""

import ctypes
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch

from ..sd_pdv_motivation_discovery.stages import Worker as NativeTraceWorker
from .placement import Worker as PlacementWorker


class TraceMixin:
    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        lib = ctypes.CDLL(os.environ["SD_PDV_CUPTI"])
        lib.sd_mark.argtypes = [ctypes.c_uint64]
        lib.sd_stop.argtypes = [ctypes.c_char_p]
        lib.sd_timestamp.restype = ctypes.c_uint64
        status = lib.sd_prepare()
        if status:
            raise RuntimeError(f"Could not prepare Phase II CUPTI subscriber: {status}")
        self._prepared_trace = lib
        self._sd2_pending_capture = None
        self._capture_mapping = {}
        for ordinal in range(torch.cuda.device_count()) if hasattr(lib,"sd_context_device_id") else ():
            with torch.cuda.device(ordinal):
                key = lib.sd_context_device_id()
                if key < 0 or key in self._capture_mapping:
                    raise RuntimeError(f"Could not identify CUPTI context for CUDA ordinal {ordinal}: {key}")
                self._capture_mapping[key] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[ordinal]
        sampler=self.model_runner.rejection_sampler
        if sampler is not None and os.environ.get("SD2_TRACE_SAMPLING"):
            worker=self

            class Accepted:
                def __call__(self,*args,**kwargs):
                    if worker._sdp_trace:
                        with worker._sdp_range("ACCEPT"):
                            return sampler(*args,**kwargs)
                    return sampler(*args,**kwargs)

                def __getattr__(self,key):
                    return getattr(sampler,key)

            self.model_runner.rejection_sampler=Accepted()

    def profile(self, is_start=True, *args, **kwargs):
        lib = self._prepared_trace
        if is_start:
            status = lib.sd_start()
            if status:
                raise RuntimeError(f"Could not start Phase II CUPTI subscriber: {status}")
            self._sdp_activity = lib
            self._sdp_ranges = []
            self._sdp_clock = [lib.sd_timestamp(), monotonic_ns()]
            self._sdp_trace = True
        elif self._sdp_trace:
            self._sdp_trace = False
            end = [lib.sd_timestamp(), monotonic_ns()]
            status = lib.sd_pause()
            if status:
                raise RuntimeError(f"Could not pause Phase II CUPTI activity: {status}")
            # The collector retains this interval. Wait for the client to drain before
            # synchronizing and writing its records.
            self._sd2_pending_capture = end
            self._sdp_activity = None
        elif self._sd2_pending_capture is not None:
            if hasattr(self.model_runner, "speculator") and hasattr(self.model_runner.speculator, "draft_stream"):
                self.model_runner.speculator.draft_stream.synchronize()
            torch.cuda.synchronize()
            out = Path(os.environ["SD_PDV_ACTIVITY_OUT"])
            status = lib.sd_stop(os.fsencode(out.with_suffix(".csv")))
            with out.with_suffix(".ranges.json").open("x") as stream:
                json.dump(dict(clock_start=self._sdp_clock, clock_end=self._sd2_pending_capture,
                               status=status,ranges=self._sdp_ranges,
                               **({"activity_device_uuid":self._capture_mapping}
                                  if self._capture_mapping else {}),
                               collector=("driver_only" if "SD2_CUPTI_DRIVER_ONLY" in os.environ
                                          else "launch_callbacks"),
                               kernel_only="SD2_CUPTI_KERNEL_ONLY" in os.environ,
                               write_after_drain=True),
                          stream, separators=(",", ":"))
            self._sd2_pending_capture = None
            if status:
                raise RuntimeError(f"Could not write Phase II CUPTI activity: {status}")


class Worker(TraceMixin, NativeTraceWorker):
    pass


class PlacedWorker(TraceMixin, NativeTraceWorker, PlacementWorker):
    pass
