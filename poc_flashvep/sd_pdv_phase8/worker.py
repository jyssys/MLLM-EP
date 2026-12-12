"""Mark remote-only control and feature staging on the pinned paths."""

from contextlib import contextmanager, nullcontext
from functools import wraps
from inspect import getsource
import os
from textwrap import dedent
from time import monotonic_ns
from types import MethodType

from ..sd_pdv_phase4 import shared_draft
from ..sd_pdv_phase4.actor_trace import Worker as PhysicalShared
from ..sd_pdv_phase5 import peer_control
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


class FeatureStagingMixin:
    """Add physical marks without moving or synchronizing a tensor."""

    def initialize_from_config(self, config):
        if os.environ.get("SD8_FEATURE_VIEW_MARKS")!="1":
            return super().initialize_from_config(config)

        def install():
            worker=self
            proposer=worker.model_runner.speculator
            if not isinstance(proposer,shared_draft.Proxy):
                return

            def mark(label,proxy,batch,count,**metadata):
                if not worker._sdp_trace or not any(batch.is_prefilling_np[:count]):
                    return nullcontext()

                @contextmanager
                def tag():
                    with worker._sdp_range(label) as row:
                        row["shape"]=dict(req=list(batch.req_ids[:count]),lane=proxy.lane,tick=proxy.tick,
                                          prefill=batch.is_prefilling_np[:count].tolist(),**metadata)
                        yield

                return tag()

            def copy_view(proxy,view,value,key,batch,count):
                with mark("SD8_REMOTE_FEATURE_VIEW_WRITE",proxy,batch,count,
                          tensor=key,payload_bytes=value.nbytes):
                    return view.copy_(value)

            def pack_on_peer(proxy,destination,source,batch,count):
                payload=sum(t.nbytes for t in source)
                with mark("SD8_REMOTE_PEER_PACK",proxy,batch,count,payload_bytes=payload):
                    return peer_control.torch._foreach_copy_(destination,source,non_blocking=True)

            def wait_sender_event(proxy):
                start=monotonic_ns()
                proxy.ready_event.synchronize()
                end=monotonic_ns()
                if worker.sd6_sink.on:
                    worker.sd6_sink.emit("sd8_peer_sender_wait",start,end=end,
                                         lane=proxy.lane,tick=proxy.tick)

            if type(proposer) is shared_draft.Proxy:
                original=shared_draft.Proxy.propose
                old="view.copy_(value)"
                new="observe_copy(self,view,value,key,batch,n)"
                source=dedent(getsource(original))
                context=vars(shared_draft)|{"observe_copy":copy_view}
            elif type(proposer) is peer_control.Proxy and proposer.peer_control:
                original=peer_control.Proxy.propose
                old="torch._foreach_copy_(destinations,sources,non_blocking=True)"
                new="observe_copy(self,destinations,sources,batch,n)"
                source=dedent(getsource(original))
                parent="return super().propose(*args,**kwargs)"
                wait="self.ready_event.synchronize()"
                if source.count(parent)!=1 or source.count(wait)!=1:
                    raise RuntimeError("The pinned peer fallback or wait changed.")
                source=source.replace(parent,"return shared_proxy.propose(self,*args,**kwargs)")
                source=source.replace(wait,"observe_wait(self)")
                context=vars(peer_control)|{"observe_copy":pack_on_peer,
                                            "observe_wait":wait_sender_event,
                                            "shared_proxy":shared_draft.Proxy}
            else:
                raise RuntimeError("No pinned feature staging path matches this worker.")
            if source.count(old)!=1:
                raise RuntimeError("The pinned feature staging statement changed.")
            exec(compile(source.replace(old,new),"<phase8_feature_staging>","exec"),context)
            observed=context["propose"]

            @wraps(original)
            def dispatch(proxy,*args,**kwargs):
                if worker._sdp_trace:
                    return observed(proxy,*args,**kwargs)
                return original(proxy,*args,**kwargs)

            proposer.propose=MethodType(dispatch,proposer)

        # The Phase VI wrapper must retain the marked implementation as its
        # inner proposer. Install just before it binds the original method.
        original=legacy.replace

        def replace(owner,name,wrapper):
            if name=="propose" and isinstance(owner,shared_draft.Proxy):
                install()
            return original(owner,name,wrapper)

        try:
            legacy.replace=replace
            return super().initialize_from_config(config)
        finally:
            legacy.replace=original


class SharedPhysicalEvents(FeatureStagingMixin,legacy.SharedPhysicalEvents):
    pass


class PeerPhysicalEvents(FeatureStagingMixin,legacy.ProtocolMixin,PhysicalShared):
    """Use the existing peer runner with the same activity collector."""

    def _make_model_runner(self):
        return Peer._make_model_runner(self)
