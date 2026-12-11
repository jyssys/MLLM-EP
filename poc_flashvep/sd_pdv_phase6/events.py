"""Buffered observation on the host's CLOCK_MONOTONIC. No device waits."""

import json
import mmap
import os
from pathlib import Path
from time import monotonic_ns


class Switch:
    def __init__(self, path, write=False):
        with open(path, "r+b" if write else "rb") as stream:
            self.page = mmap.mmap(stream.fileno(), 1, access=mmap.ACCESS_WRITE if write else mmap.ACCESS_READ)

    @property
    def on(self):
        return self.page[0] == 1

    def set(self, state):
        self.page[0] = int(state)


class Sink:
    def __init__(self, path, role, gpu, switches=None):
        self.path = Path(path)
        self.role = role
        self.gpu = gpu
        self.switches = switches
        self.active = False
        self.rows = None
        self.serial = 0

    @property
    def on(self):
        return self.switches.on if self.switches else self.active

    def emit(self, event, stamp=None, **fields):
        if self.rows is None:
            self.rows = self.path.open("x", buffering=256 * 1024)
            self.write("clock", monotonic_ns(), clock="CLOCK_MONOTONIC",
                       role=self.role, gpu=self.gpu, pid=os.getpid())
        self.write(event, monotonic_ns() if stamp is None else stamp, **fields)

    def write(self, event, stamp, **fields):
        self.serial += 1
        row = {"e": event, "t": stamp, "i": self.serial} | fields
        self.rows.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def flush(self):
        if self.rows is not None:
            self.rows.flush()
