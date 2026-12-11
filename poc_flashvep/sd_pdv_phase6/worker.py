"""Request and batch instrumentation for synchronous TP1 paths."""

from contextlib import contextmanager, nullcontext
from functools import wraps
from inspect import getsource
import os
from time import monotonic_ns, sleep

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import NixlPullConnectorScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.worker.gpu_worker import Worker as VllmWorker

from ..sd_pdv_phase2.placement import PlacementMixin, Worker as Placed
from ..sd_pdv_phase2.trace import Worker as Physical
from ..sd_pdv_phase2.trace import PlacedWorker as PhysicalPlaced
from ..sd_pdv_phase4 import shared_draft
from ..sd_pdv_phase4.actor_trace import Worker as PhysicalShared
from ..sd_pdv_phase4.shared_draft import Proxy, Worker as Shared
from ..sd_pdv_phase5.peer_control import Worker as Peer
from .events import Sink, Switch


def replace(owner, name, wrapper):
    old = getattr(owner, name)
    setattr(owner, name, wraps(old)(wrapper(old)))


def batch_fields(batch, scheduler, positions):
    ids = batch.req_ids
    return dict(ids=ids,prefill=batch.is_prefilling_np.tolist(),
                scheduled=batch.num_scheduled_tokens.tolist(),
                position=positions[batch.idx_mapping_np].tolist(),
                candidates=[len(scheduler.scheduled_spec_decode_tokens.get(req, ())) for req in ids])


def scheduler_hooks(sink):
    if getattr(Scheduler, "_sd6_installed", False):
        raise RuntimeError("Phase VI expects one TP1 EngineCore per process.")

    def admission(old):
        def tracked(self, request):
            if sink.on:
                sink.emit("admit", req=request.request_id,
                          position=request.num_computed_tokens, prompt=request.num_prompt_tokens)
            return old(self, request)
        return tracked

    def allocation(old):
        def tracked(self, request, blocks, num_external_tokens):
            if sink.on and num_external_tokens > 0:
                params = request.kv_transfer_params or {}
                if params.get("do_remote_prefill"):
                    sink.emit("kv_need", req=request.request_id, tokens=num_external_tokens,
                              source=params.get("remote_request_id"))
            return old(self, request, blocks, num_external_tokens)
        return tracked

    def loaded(old):
        def tracked(self, output):
            if sink.on:
                for req in sorted(output.finished_recving or ()):
                    sink.emit("kv_scheduler_ready", req=req)
            return old(self, output)
        return tracked

    def update(old):
        def tracked(self, scheduler_output, model_runner_output, *args, **kwargs):
            result = old(self, scheduler_output, model_runner_output, *args, **kwargs)
            if sink.on:
                stamp = monotonic_ns()
                out = [item for group in result.values() for item in group.outputs]
                if out:
                    sink.emit("commit", stamp,
                              ids=[item.request_id for item in out],
                              committed=[len(item.new_token_ids) for item in out],
                              candidates=[len(scheduler_output.scheduled_spec_decode_tokens.get(item.request_id, ()))
                                          for item in out],
                              finished=[item.finished for item in out],
                              kv_export=[bool(item.kv_transfer_params) for item in out])
            return result
        return tracked

    replace(Scheduler, "add_request", admission)
    replace(Scheduler, "_update_from_kv_xfer_finished", loaded)
    replace(Scheduler, "update_from_output", update)
    replace(NixlPullConnectorScheduler, "update_state_after_alloc", allocation)
    Scheduler._sd6_installed = True


class NixlProbe:
    """Collect READ post and completion telemetry through the installed NIXL API."""
    def __init__(self, inner, owner, sink):
        self.inner = inner
        self.owner = owner
        self.sink = sink
        self.req = None
        self.serial = 0
        self.posts = {}

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def transfer(self, handle, *args, **kwargs):
        if not self.sink.on or self.req is None:
            return self.inner.transfer(handle, *args, **kwargs)
        start = monotonic_ns()
        result = self.inner.transfer(handle, *args, **kwargs)
        self.serial+=1
        self.posts[id(handle)]=self.serial
        self.sink.emit("kv_post", stamp=start, end=monotonic_ns(), req=self.req,
                       handle=self.serial)
        return result

    def get_xfer_telemetry(self, handle):
        result = self.inner.get_xfer_telemetry(handle)
        index=self.posts.pop(id(handle),None)
        if self.sink.on and result is not None:
            req = next((key for key, handles in self.owner._recving_transfers.items()
                        if handle in handles), None)
            if req is not None:
                self.sink.emit("kv_raw", req=req, handle=index,
                               duration_us=float(result.xferDuration),
                               post_us=float(result.postDuration),
                               bytes=int(result.totalBytes), descs=int(result.descCount))
        return result


def nixl_hooks(sink):
    if not has_kv_transfer_group():
        return
    worker = getattr(get_kv_transfer_group(), "connector_worker", None)
    if worker is None or not hasattr(worker, "_read_blocks_for_req"):
        raise RuntimeError("Phase VI expects the pinned NIXL pull worker.")
    worker.nixl_wrapper = probe = NixlProbe(worker.nixl_wrapper, worker, sink)

    def begin(old):
        def tracked(req, meta):
            if not sink.on:
                return old(req, meta)
            probe.req = req
            try:
                return old(req, meta)
            finally:
                probe.req = None
        return tracked

    def finish(old):
        def tracked(*args, **kwargs):
            result = old(*args, **kwargs)
            if sink.on:
                for req in sorted(result.finished_recving):
                    sink.emit("kv_device_poll_ready", req=req)
            return result
        return tracked

    replace(worker, "_read_blocks_for_req", begin)
    replace(worker, "get_transfer_results", finish)


class SocketProbe:
    """Observe the existing target-side socket. Do not change its messages."""
    def __init__(self, conn, sink, delay_us):
        self.conn = conn
        self.sink = sink
        self.delay_us = delay_us
        self.pending = None

    def __getattr__(self, name):
        return getattr(self.conn, name)

    def send(self, msg, *args, **kwargs):
        if not self.sink.on or not msg or msg[0] != "propose":
            return self.conn.send(msg, *args, **kwargs)
        lane, tick, ids = msg[1:4]
        self.pending = lane,tick
        if self.delay_us:
            begin = monotonic_ns()
            sleep(self.delay_us / 1e6)
            self.sink.emit("injected", begin, end=monotonic_ns(), lane=lane, tick=tick)
        start = monotonic_ns()
        result = self.conn.send(msg, *args, **kwargs)
        payload = msg[-1]
        self.sink.emit("tx", start, end=monotonic_ns(), lane=lane, tick=tick, ids=ids,
                       prefill=msg[6], tokens=msg[4],
                       feature_bytes=sum(n for key,(_,_,n) in payload.items()
                                         if key.startswith("aux") or key=="last_hidden_states"),
                       control_bytes=sum(n for key,(_,_,n) in payload.items()
                                         if not key.startswith("aux") and key!="last_hidden_states"))
        return result

    def recv(self, *args, **kwargs):
        result = self.conn.recv(*args, **kwargs)
        if self.pending is not None:
            lane,tick = self.pending
            self.pending = None
            if result[:2] == ("tokens",tick):
                self.sink.emit("rx", lane=lane, tick=tick, reply_bytes=len(result[2][-1]))
        return result


def pack_probe(sink, proposer, mark=None):
    """Time the existing blocking .cpu(); do not insert a device wait."""
    original=shared_draft.pack_control
    source=getsource(original)
    anchor="packet=torch.cat(pieces).cpu().numpy().tobytes()"
    if source.count(anchor)!=1:
        raise RuntimeError("The pinned packed control boundary changed.")
    source=source.replace(anchor,
        "device_packet=torch.cat(pieces)\n"
        "    packet=observed_host_packet(device_packet)")
    timings=[]

    def observed_packet(packet):
        start=monotonic_ns()
        with (mark("PACK_CONTROL_D2H",packet.nbytes) if mark else nullcontext()):
            cpu=packet.cpu()
        materialized=monotonic_ns()
        result=cpu.numpy().tobytes()
        timings.append((start,materialized,monotonic_ns(),packet.nbytes))
        return result

    scope=vars(shared_draft) | {"observed_host_packet":observed_packet}
    exec(compile(source,"<phase6_packed_control>","exec"),scope)
    inner=scope["pack_control"]

    @wraps(original)
    def tracked(values):
        if not sink.on:
            return original(values)
        timings.clear()
        start=monotonic_ns()
        result=inner(values)
        end=monotonic_ns()
        (copy,ready,serialized,nbytes),=timings
        sink.emit("pack", start,end=end,lane=proposer.lane,tick=proposer.tick,
                  copy_enter=copy,copy_return=ready,serialize_end=serialized,bytes=nbytes)
        return result

    shared_draft.pack_control=tracked


class ProtocolMixin:
    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        self.sd6_sink = sink = Sink(os.environ["SD6_TRACE_PATH"], os.environ["SD6_ROLE"],
                                   int(os.environ["SD6_PHYSICAL_GPU"]))
        self.sd6_switch = (Switch(os.environ["SD6_SWITCH"],write=True)
                           if "SD6_ACTOR_LEADER" in os.environ else None)
        self.sd6_physical = os.environ.get("SD6_MODE") == "cupti"
        self.sd6_paused = False
        if not self.use_v2_model_runner:
            raise RuntimeError("Phase VI requires the V2 Model Runner.")
        scheduler_hooks(sink)
        nixl_hooks(sink)
        runner = self.model_runner
        self.sd6_batch = 0
        self.sd6_ids = []

        def gather(old):
            def tracked(scheduler, dummy_run):
                batch, count = old(scheduler, dummy_run)
                if sink.on and batch is not None and not dummy_run:
                    self.sd6_ids = batch.req_ids
                    sink.emit("batch", b=self.sd6_batch,
                              **batch_fields(batch,scheduler,runner.req_states.num_computed_tokens_np))
                return batch,count
            return tracked

        def execute(old):
            def tracked(*args, **kwargs):
                if not sink.on:
                    return old(*args, **kwargs)
                self.sd6_batch += 1
                self.sd6_ids = []
                start = monotonic_ns()
                result = old(*args, **kwargs)
                if self.sd6_ids:
                    sink.emit("target_submit", start, end=monotonic_ns(), b=self.sd6_batch)
                return result
            return tracked

        def span(event):
            def install(old):
                def tracked(*args, **kwargs):
                    if not sink.on or not self.sd6_ids:
                        return old(*args, **kwargs)
                    start = monotonic_ns()
                    result = old(*args, **kwargs)
                    sink.emit(event, start, end=monotonic_ns(), b=self.sd6_batch)
                    return result
                return tracked
            return install

        replace(runner, "gather_batch_req_state", gather)
        replace(runner, "execute_model", execute)
        replace(runner, "sample_tokens", span("sample_submit"))
        replace(runner, "sample", span("sample_inner"))
        replace(runner, "postprocess_sampled", span("sample_postprocess"))
        proposer = runner.speculator
        if proposer is None:
            return
        if isinstance(proposer, Proxy):
            proposer.conn = SocketProbe(proposer.conn,sink,int(os.environ.get("SD6_DELAY_US","0")))
            dma=None
            if self.sd6_physical and os.environ.get("SD6_DMA_MARKS")=="1":
                @contextmanager
                def dma(label, payload_bytes):
                    if not self._sdp_trace:
                        yield
                        return
                    with self._sdp_range(label) as row:
                        row["shape"]=dict(lane=proposer.lane,tick=proposer.tick,
                                          req=self.sd6_ids,payload_bytes=payload_bytes)
                        yield

                def proposal_h2d(old):
                    def tracked(frame,device):
                        with dma("PROPOSAL_H2D",len(frame[-1])):
                            return old(frame,device)
                    return tracked

                replace(shared_draft,"decode",proposal_h2d)
            if proposer.control=="packed":
                pack_probe(sink,proposer,dma)

            def boundary(old):
                def tracked(*args, **kwargs):
                    if not sink.on or not self.sd6_ids:
                        return old(*args, **kwargs)
                    tick = proposer.tick
                    prior_events=getattr(proposer,"event_wait_s",None)
                    start = monotonic_ns()
                    result = old(*args,**kwargs)
                    if tick != proposer.tick:
                        event_wait=(round((proposer.event_wait_s-prior_events)*1e9)
                                    if prior_events is not None else None)
                        sink.emit("remote_call", start,end=monotonic_ns(),b=self.sd6_batch,
                                  lane=proposer.lane,tick=tick,sender_event_wait_ns=event_wait)
                    return result
                return tracked
            replace(proposer, "propose", boundary)
        elif isinstance(proposer,PlacementMixin):
            def placed_span(old):
                def tracked(*args, **kwargs):
                    if not sink.on or not self.sd6_ids:
                        return old(*args, **kwargs)
                    counters=("target_to_draft_bytes","draft_to_target_bytes","feature_bytes")
                    before=[getattr(proposer,k) for k in counters]
                    start=monotonic_ns()
                    result=old(*args, **kwargs)
                    sink.emit("placed_draft_host",start,end=monotonic_ns(), b=self.sd6_batch,
                              **{k:getattr(proposer,k)-n for k,n in zip(counters,before,strict=True)})
                    return result
                return tracked

            def peer_submit(old):
                def tracked(payload):
                    if not sink.on or not self.sd6_ids:
                        return old(payload)
                    start=monotonic_ns()
                    result=old(payload)
                    sink.emit("placed_pack_and_copy_submit",start,end=monotonic_ns(),
                              b=self.sd6_batch,packed_bytes=result[1])
                    return result
                return tracked

            replace(proposer,"propose",placed_span)
            if proposer.peer is not None:
                replace(proposer.peer,"copy",peer_submit)
        else:
            replace(proposer, "propose", span("draft_submit"))
        for attr, event in (("observe_verification", "draft_rollback"),
                            ("prepare_context_anchor", "context_anchor"),
                            ("_precompute_context_kv", "context_kv")):
            if hasattr(proposer, attr):
                replace(proposer, attr, span(event))

    def profile(self, is_start=True, *args, **kwargs):
        if is_start:
            if self.sd6_physical:
                super().profile(is_start, *args, **kwargs)
            self.sd6_sink.active = True
            self.sd6_sink.emit("enabled")
            if self.sd6_switch:
                self.sd6_switch.set(True)
            return
        self.sd6_sink.active = False
        if self.sd6_switch:
            self.sd6_switch.set(False)
        if not self.sd6_physical or self.sd6_paused:
            self.sd6_sink.emit("drained")
            self.sd6_sink.flush()
        if self.sd6_physical:
            self.sd6_paused = True
            return super().profile(is_start,*args,**kwargs)


class NativeEvents(ProtocolMixin, VllmWorker):
    pass


class SharedEvents(ProtocolMixin, Shared):
    pass


class PeerEvents(ProtocolMixin, Peer):
    pass


class PlacedEvents(ProtocolMixin, Placed):
    pass


class NativePhysicalEvents(ProtocolMixin, Physical):
    pass


class SharedPhysicalEvents(ProtocolMixin, PhysicalShared):
    pass


class PlacedPhysicalEvents(ProtocolMixin, PhysicalPlaced):
    pass
