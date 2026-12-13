"""Snapshot host event fields and write them after the measurement window."""

import json

from ..sd_pdv_phase6.events import Sink


def snapshot(value):
    if isinstance(value, (list,tuple)):
        return tuple(snapshot(v) for v in value)
    if isinstance(value,dict):
        return {k:snapshot(v) for k,v in value.items()}
    return value


class BufferedSink(Sink):
    limit=300_000

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.buffer=[]

    def write(self,event,stamp,**fields):
        if len(self.buffer)>=self.limit:
            raise RuntimeError("The deferred host observer exceeded its record limit.")
        self.serial+=1
        self.buffer.append({"e":event,"t":stamp,"i":self.serial}|
                           {k:snapshot(v) for k,v in fields.items()})

    def flush(self):
        if self.rows is None:
            return
        for event in self.buffer:
            self.rows.write(json.dumps(event,separators=(",",":"),allow_nan=False)+"\n")
        self.buffer.clear()
        self.rows.flush()
