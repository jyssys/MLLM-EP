"""Capture Native Draft kernels in the dedicated shared process."""

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch

from ..sd_pdv_motivation_discovery.stages import Worker as NativeStageWorker
from .shared_draft import Worker as SharedWorker
from .trace import DeferStop
from ..sd_pdv_phase2.trace import TraceMixin


class Worker(DeferStop,TraceMixin,NativeStageWorker,SharedWorker):
    """Give only Target lane zero control of the shared collector."""

    def profile(self,is_start=True,*args,**kwargs):
        proxy=self.model_runner.speculator
        if proxy.lane==0:
            action="start" if is_start else ("mark_end" if self._sdp_trace else "flush")
            proxy.conn.send(("trace",proxy.lane,action))
            if not proxy.conn.poll(90):
                raise TimeoutError("Shared actor trace control did not return")
            response=proxy.conn.recv()
            if response!=("traced",action):
                raise RuntimeError(f"Shared actor did not capture: {response!r}")
        return super().profile(is_start,*args,**kwargs)


class Capture:
    def __init__(self,lib_path,out,uuid):
        self.lib=ctypes.CDLL(lib_path)
        if not hasattr(self.lib,"sd_context_device_id"):
            raise ValueError("Shared Draft tracing requires a collector with physical device mapping.")
        self.lib.sd_mark.argtypes=[ctypes.c_uint64]
        self.lib.sd_stop.argtypes=[ctypes.c_char_p]
        self.lib.sd_timestamp.restype=ctypes.c_uint64
        if self.lib.sd_prepare():
            raise RuntimeError("Could not initialize the Draft CUPTI subscriber")
        self.device=self.lib.sd_context_device_id()
        if self.device<0:
            raise RuntimeError("Could not resolve the Draft GPU CUPTI device")
        self.out,self.uuid=Path(out),uuid
        self.active=False
        self.rows=[]
        self.left=self.right=None

    def switch(self, action):
        if action=="start":
            if self.left is not None or self.lib.sd_start():
                raise RuntimeError("Could not start the Draft CUPTI capture")
            self.active=True
            self.left=[self.lib.sd_timestamp(),monotonic_ns()]
        elif action=="mark_end":
            if not self.active:
                raise RuntimeError("No active Draft capture")
            self.active=False
            self.right=[self.lib.sd_timestamp(),monotonic_ns()]
        elif action=="flush":
            if self.active or self.right is None:
                raise RuntimeError("The Draft capture window is still open")
            torch.cuda.synchronize()
            status=self.lib.sd_stop(os.fsencode(self.out.with_suffix(".csv")))
            with self.out.with_suffix(".ranges.json").open("x") as f:
                json.dump(dict(clock_start=self.left,clock_end=self.right,status=status,
                               ranges=self.rows,activity_device_uuid={self.device:self.uuid},
                               collector=("actor_driver_only" if "SD2_CUPTI_DRIVER_ONLY" in os.environ
                                          else "actor_launch_callbacks"),
                               kernel_only="SD2_CUPTI_KERNEL_ONLY" in os.environ,
                               write_after_drain=True),f,separators=(",",":"))
            if status:
                raise RuntimeError(f"Write Draft CUPTI records failed: {status}")
        else:
            raise ValueError("Unknown Draft activity command")

    @contextmanager
    def range(self,label,shape):
        if not self.active:
            yield
            return
        ident=len(self.rows)+1
        row=dict(id=ident,label=label,start_ns=monotonic_ns(),shape=shape)
        self.rows.append(row)
        if self.lib.sd_mark(ident):
            raise RuntimeError("Could not mark Draft kernels")
        try:
            yield
        finally:
            row["end_ns"]=monotonic_ns()
            if self.lib.sd_pop():
                raise RuntimeError("Could not retire Draft kernel mark")
