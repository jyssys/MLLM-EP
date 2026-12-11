"""Observe the synchronous Shared Drafter without changing its protocol."""

from contextlib import nullcontext
import os
from time import monotonic_ns
from unittest.mock import patch

from ..sd_pdv_phase5 import shared_actor
from .events import Sink, Switch


class TimedActor(shared_actor.AccountedActor):
    def __init__(self, a):
        self.dma_marks = os.environ.get("SD6_DMA_MARKS")=="1"
        if self.dma_marks:
            with patch.object(shared_actor,"compile",compile_actor_copy,create=True):
                super().__init__(a)
        else:
            super().__init__(a)
        self.sink = Sink(os.environ["SD6_ACTOR_PATH"], "draft",
                         int(os.environ["SD6_ACTOR_GPU"]), Switch(os.environ["SD6_ACTOR_SWITCH"]))
        self.timing = None
        self.message_meta = ()
        scope = self._propose.__globals__
        encode = scope["encode"]

        def measured(tensor):
            if self.timing is None:
                return encode(tensor)
            index=len(self.timing["encode"])
            lane,tick,ids=self.message_meta[index]
            before = monotonic_ns()
            region=(self.capture.range("PROPOSAL_D2H",dict(lane=lane,tick=tick,req=ids))
                    if self.dma_marks and self.capture else nullcontext())
            with region:
                result = encode(tensor)
            self.timing["encode"].append([before, monotonic_ns()])
            return result

        scope["encode"] = measured

    def allocate(self, count, width):
        super().allocate(count, width)
        propose = self.draft.propose

        def measured(*args, **kwargs):
            timing = self.timing
            if timing is None:
                return propose(*args, **kwargs)
            timing["submit"] = monotonic_ns()
            answer = propose(*args, **kwargs)
            timing["submitted"] = monotonic_ns()
            return answer

        self.draft.propose = measured

    def sd6_peer_copy(self, source, lane, seq, ids, key):
        visible=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        src=visible[source.device.index]
        dst=visible[self.device.index]
        capture=(self.capture.range("FEATURE_PEER_COPY",
                 dict(lane=lane,tick=seq,req=ids,tensor=key,payload_bytes=source.nbytes,
                      source_tensor_uuid=src,destination_tensor_uuid=dst))
                 if self.capture else nullcontext())
        with capture:
            return source.to(self.device,non_blocking=True)

    def propose(self, messages, ready_times):
        if not self.sink.on:
            return super().propose(messages, ready_times)
        timing = self.timing = {"encode": []}
        self.message_meta=[(m[1],m[2],m[3]) for m in messages]
        start = monotonic_ns()
        try:
            answer = super().propose(messages, ready_times)
            end = monotonic_ns()
        finally:
            self.timing = None
            self.message_meta = ()
        self.sink.emit("actor", start, end=end,
                       lanes=[int(m[1]) for m in messages], ticks=[int(m[2]) for m in messages],
                       ids=[m[3] for m in messages],
                       ready=[round(t * 1e9) for t in ready_times], **timing)
        return answer

    def stats(self):
        self.sink.flush()
        return super().stats()


def compile_actor_copy(source, filename, mode, *args, **kwargs):
    if filename=="<phase5-actor-propose>":
        line="f[key]=source[:t].to(self.device,non_blocking=True)"
        if source.count(line)!=1:
            raise RuntimeError("The pinned mapped-peer copy boundary changed.")
        source=source.replace(line,"f[key]=self.sd6_peer_copy(source[:t],lane,seq,ids,key)")
    return compile(source,filename,mode,*args,**kwargs)


def main():
    shared_actor.AccountedActor = TimedActor
    shared_actor.main()


if __name__ == "__main__":
    main()
