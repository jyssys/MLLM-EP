"""Mark work that packs the synchronous remote control packet."""

from contextlib import nullcontext
from functools import wraps
from inspect import getsource
from time import monotonic_ns

from ..sd_pdv_phase4 import shared_draft
from ..sd_pdv_phase4.actor_trace import Worker as PhysicalShared
from ..sd_pdv_phase5.peer_control import Worker as Peer
from ..sd_pdv_phase6 import worker as legacy
from ..sd_pdv_phase6.worker import (
    NativeEvents, NativePhysicalEvents, PeerEvents, PlacedEvents,
    PlacedPhysicalEvents, SharedEvents, SharedPhysicalEvents,
)


def pack_probe(sink, proposer, mark=None):
    original=shared_draft.pack_control
    source=getsource(original)
    start="    cursor,header,pieces=0,[],[]\n"
    end="    packet=torch.cat(pieces).cpu().numpy().tobytes()\n"
    if source.count(start)!=1 or source.count(end)!=1:
        raise RuntimeError("The pinned remote control code changed.")
    head,body=source.split(start,1)
    body,tail=body.split(end,1)
    kernel_ops=start+body+"    device_packet=torch.cat(pieces)\n"
    source=(head+"    with pack_region():\n"
            +"".join("    "+line for line in kernel_ops.splitlines(keepends=True))
            +"    packet=observe_packet(device_packet)\n"+tail)
    timings=[]

    def region():
        return mark("SD8_REMOTE_CONTROL_PACK",0) if mark else nullcontext()

    def packet(tensor):
        start=monotonic_ns()
        with (mark("PACK_CONTROL_D2H",tensor.nbytes) if mark else nullcontext()):
            cpu=tensor.cpu()
        ready=monotonic_ns()
        payload=cpu.numpy().tobytes()
        timings.append((start,ready,monotonic_ns(),tensor.nbytes))
        return payload

    namespace=vars(shared_draft)|{"pack_region":region,"observe_packet":packet}
    exec(compile(source,"<phase8_remote_control_pack>","exec"),namespace)
    inner=namespace["pack_control"]

    @wraps(original)
    def tracked(values):
        if not sink.on:
            return original(values)
        timings.clear()
        start=monotonic_ns()
        ans=inner(values)
        end=monotonic_ns()
        (copy,ready,serialize,nbytes),=timings
        sink.emit("pack",start,end=end,lane=proposer.lane,tick=proposer.tick,
                  copy_enter=copy,copy_return=ready,serialize_end=serialize,bytes=nbytes)
        return ans

    shared_draft.pack_control=tracked


legacy.pack_probe=pack_probe


class PeerPhysicalEvents(legacy.ProtocolMixin,PhysicalShared):
    """Use the existing peer runner with the same activity collector."""

    def _make_model_runner(self):
        return Peer._make_model_runner(self)
