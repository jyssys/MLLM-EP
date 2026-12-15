"""Count and tag the existing peer traffic. Coalesce DFlash's bonus embedding."""

from functools import wraps
from inspect import getsource
import json
import os
from pathlib import Path
from textwrap import dedent
from time import monotonic_ns
from types import MethodType

import torch
from torch import nn

from ..sd_pdv_phase2 import placement as placed
from ..sd_pdv_phase4 import placed as fallback
from ..sd_pdv_phase6 import worker as traced
from ..sd_pdv_phase7.common import write
from ..sd_pdv_motivation_discovery.stages import Worker as StageWorker
from .nsight_marks import NsightMarks


def bonus_ids(index, sampled, last, next_prefill):
    # DFlash's Triton kernel indexes both raw pointers by request slot.
    # last_sampled is [slots, 1]. next_prefill is [lookahead, slots].
    return torch.where(sampled[:len(index)] > 0, last.reshape(-1)[index],
                       next_prefill.reshape(-1)[index]).to(torch.int32)


class StagedEmbedding(nn.Module):
    """A graph-stable input buffer. This module contains no vocabulary matrix."""

    def __init__(self, mask, rows, width):
        super().__init__()
        state = mask.expand(rows, -1).clone()
        self.register_buffer("state", state, persistent=False)
        self.width = width

    def forward(self, ids):
        return self.state[:ids.shape[0]]

    def stage(self, bonus):
        self.state[:len(bonus)*self.width:self.width].copy_(bonus)


def compiled_transport(worker, region):
    source = dedent(getsource(placed.PeerBuffer.copy))
    replacements = {
        "torch._foreach_copy_(mids,list(tensors.values()),non_blocking=True)":
            "send_pack(mids,list(tensors.values()))",
        "self.dst[:length].copy_(self.src[:length],non_blocking=True)":
            "send_peer(self.dst[:length],self.src[:length])",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError("Pinned packed transport source changed.")
        source = source.replace(old,new)

    def pack(dest, src):
        with region("UM_PACK", sum(t.nbytes for t in src)):
            return torch._foreach_copy_(dest,src,non_blocking=True)

    def peer(dest, src):
        with region("UM_VD_COPY", src.nbytes):
            return dest.copy_(src,non_blocking=True)

    namespace = vars(placed) | dict(send_pack=pack,send_peer=peer)
    exec(compile(source,"<unified_packed_observer>","exec"),namespace)
    return namespace["copy"]


def compiled_placement(region):
    source = dedent(getsource(placed.PlacementMixin.propose))
    old = "target_tokens = proposed.to(self.target, non_blocking=True)"
    if source.count(old) != 1 or source.count("super().propose(") != 2:
        raise RuntimeError("Pinned proposal placement changed.")
    source = source.replace(old,"target_tokens = return_tokens(self,proposed)")
    source = source.replace("super().propose(","super(PlacementMixin,self).propose(")

    def transfer(draft, value):
        with region("UM_DV_COPY", value.nbytes):
            return value.to(draft.target, non_blocking=True)

    namespace = vars(placed) | dict(return_tokens=transfer)
    exec(compile(source,"<unified_proposal_observer>","exec"),namespace)
    return namespace["propose"]


class MeasuredPlacement:
    def _make_model_runner(self):
        use_fallback = os.environ.get("SDUM_FALLBACK") == "1"
        runner = (fallback.Worker._make_model_runner(self) if use_fallback
                  else super()._make_model_runner())
        draft = runner.speculator
        off = os.environ["SDUM_EMBEDDING"] == "off"
        folder = Path(os.environ["SDUM_OUT"])
        self.um_folder = folder
        self.um_records = []
        self.um_frame = None
        self.um_flushed = 0
        self.um_staged = None
        self.um_audit = {}
        if not draft.peer or not draft.mirror:
            raise ValueError("The comparison requires mirrored blocks and packed peer copies.")
        if off and not isinstance(draft, placed.PlacedDFlash):
            raise ValueError("Weightless staged queries require DFlash.")
        native_copy = draft.peer.copy
        native_propose = draft.propose
        native_load = draft.load_model
        target_embedding = None
        live_check = off and os.environ.get("SDUM_LIVE_CHECK")=="1"
        self.um_nsight = os.environ.get("SDUM_NSIGHT_PEER")=="1"
        live_examples = []

        from contextlib import contextmanager, nullcontext

        @contextmanager
        def region(label, size):
            marker = self._sdp_range(label) if hasattr(self,"_sdp_range") else nullcontext()
            with marker as row:
                frame = self.um_frame
                if row is not None and frame is not None:
                    row["shape"] = dict(req=frame["ids"], tokens=frame["tokens"],
                                        payload_bytes=size, step=frame["step"], prefill=frame["prefill"])
                active_nvtx = self.um_nsight and frame is not None
                if active_nvtx:
                    torch.cuda.nvtx.range_push(f"SDUM:{label}:{frame['step']}:{size}")
                try:
                    yield
                finally:
                    if active_nvtx:
                        torch.cuda.nvtx.range_pop()

        # The observed methods run only inside the profile window.
        traced_copy = MethodType(compiled_transport(self, region), draft.peer)
        traced_propose = MethodType(compiled_placement(region), draft)

        @wraps(native_load)
        def load(target):
            nonlocal target_embedding
            native_load(target)
            target_embedding = target.embed_input_ids
            embedding = draft.model.model.embed_tokens
            weight = embedding.weight
            head = draft.model.lm_head.weight
            record = dict(method=draft.method, mode="off" if off else "on", weight_bytes=weight.nbytes,
                          embedding_shape=list(weight.shape), embedding_dtype=str(weight.dtype),
                          resident_before_bytes=placed.parameter_storage_bytes(draft.model),
                          draft_head_bytes=head.nbytes, draft_head_device=str(head.device))
            with torch.inference_mode():
                with torch.cuda.device(draft.target):
                    ids = [0, 3, 17, 1024, 151665, 151935]
                    if isinstance(draft, placed.PlacedDFlash):
                        ids.append(draft.parallel_drafting_token_id)
                    tokens = torch.tensor(ids, device=draft.target, dtype=torch.int32)
                    target_vectors = target_embedding(tokens)
                with draft.draft_scope():
                    native_vectors = embedding(tokens.to(draft.device))
                    remote_vectors = target_vectors.to(draft.device)
                    record["sample_embedding_exact"] = torch.equal(native_vectors, remote_vectors)
                    record["sample_ids"] = ids
                    if not record["sample_embedding_exact"]:
                        raise RuntimeError("The audited native draft embeddings differ from Target.")
                    if off:
                        rows = draft.max_num_reqs*draft.num_query_per_req
                        self.um_staged = StagedEmbedding(remote_vectors[-1:],rows,draft.num_query_per_req)
                        draft.model.model.embed_tokens = self.um_staged
                        record["constant_mask_vector_bytes"] = remote_vectors[-1].nbytes
                        record["draft_staging_bytes"] = self.um_staged.state.nbytes
            record["resident_after_bytes"] = placed.parameter_storage_bytes(draft.model)
            record["resident_embedding_weight_bytes"] = 0 if off else weight.nbytes
            record["draft_head_same_storage"] = head.data_ptr() == draft.model.lm_head.weight.data_ptr()
            self.um_audit = record

        pending = None

        @wraps(native_copy)
        def copy(payload):
            if off and pending is not None:
                payload = payload | {"embedding_bonus": pending}
            frame = self.um_frame
            if frame is not None:
                frame["fields"] = {key:dict(bytes=v.nbytes,shape=list(v.shape),dtype=str(v.dtype))
                                   for key,v in payload.items()}
                frame["copy_enter_ns"] = monotonic_ns()
                result, size = traced_copy(payload)
                frame["copy_return_ns"] = monotonic_ns()
                frame["packed_bytes"] = size
            else:
                result, size = native_copy(payload)
            if off and pending is not None:
                if frame is None:
                    self.um_staged.stage(result["embedding_bonus"])
                else:
                    with region("UM_EMBED_STAGE",pending.nbytes):
                        self.um_staged.stage(result["embedding_bonus"])
            return result,size

        @wraps(native_propose)
        def propose(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                    aux_hidden_states, num_sampled, num_rejected, last_sampled,
                    next_prefill_tokens, temperature, seeds, **kwargs):
            nonlocal pending
            batch = input_batch
            host_trace = getattr(self,"sd6_sink",None)
            observed = getattr(self,"_sdp_trace",False) or (self.um_nsight and host_trace and host_trace.on)
            active = observed and batch.req_ids and not (
                kwargs.get("dummy_run") or kwargs.get("is_profile"))
            frame = None
            if active:
                frame = self.um_frame = dict(ids=list(batch.req_ids), step=draft.copy_steps,
                    tokens=[int(x) for x in batch.num_scheduled_tokens],
                    prefill=[bool(x) for x in batch.is_prefilling_np], start_ns=monotonic_ns())
            try:
                # The native memory dummy path has no valid request-slot
                # indices and skips query construction. Capture uses the
                # initialized static buffer, not a request-time transfer.
                if off and not kwargs.get("dummy_run"):
                    # In the native DFlash input kernel, only the first query
                    # token varies. The other K slots use the same mask ID.
                    with torch.cuda.device(draft.target):
                        def lookup():
                            idx = batch.idx_mapping[:batch.num_reqs]
                            return target_embedding(bonus_ids(idx,num_sampled,last_sampled,next_prefill_tokens))
                        if frame is not None:
                            with region("UM_EMBED_LOOKUP", batch.num_reqs*draft.hidden_size*2):
                                pending = lookup()
                        else:
                            pending = lookup()
                use = traced_propose if frame is not None else native_propose
                output = use(batch,attn_metadata,slot_mappings,last_hidden_states,aux_hidden_states,
                             num_sampled,num_rejected,last_sampled,next_prefill_tokens,
                             temperature,seeds,**kwargs)
                if (live_check and not kwargs.get("dummy_run") and not kwargs.get("is_profile") and
                        batch.req_ids and len(live_examples)<64 and
                        all(x.startswith(("cmpl-sd2-","cmpl-sdp-")) and "-emit" in x and "-warm" not in x
                            for x in batch.req_ids)):
                    # Explicitly blocking and never enabled for any timing arm.
                    with draft.draft_scope():
                        hold=draft.input_buffers.input_ids[:batch.num_reqs*draft.num_query_per_req].clone()
                    with torch.cuda.device(draft.target):
                        expect=target_embedding(hold.to(draft.target))
                    with draft.draft_scope():
                        exact=bool(torch.equal(self.um_staged.state[:hold.numel()],expect.to(draft.device)))
                    value=dict(real_queries=int(hold.numel()),requests=int(batch.num_reqs),
                               contains_prefill=bool(batch.is_prefilling_np.any()),
                               exact=exact,q_width=draft.num_query_per_req,served_request_ids_verified=True)
                    live_examples.append(value)
                    with (folder/"live_embedding_equality.jsonl").open("a") as f:
                        f.write(json.dumps(value,separators=(",",":"))+"\n")
                if frame is not None:
                    frame.update(end_ns=monotonic_ns(), proposal_bytes=output.nbytes,
                                 proposal_shape=list(output.shape))
                    self.um_records.append(frame)
                return output
            finally:
                pending = self.um_frame = None

        draft.load_model = load
        draft.peer.copy = copy
        draft.propose = propose
        return runner

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        draft = self.model_runner.speculator
        self.um_audit["graph_counts"] = {
            name:len(manager.graphs) for name in ("query_cudagraph_manager","prefill_cudagraph_manager",
                                                 "decode_cudagraph_manager")
            if (manager := getattr(draft,name,None)) is not None}
        self.um_audit["target_graph_counts"] = len(self.model_runner.cudagraph_manager.graphs)
        write(self.um_folder/"embedding_runtime.json",self.um_audit)
        return result

    def profile(self, is_start=True, *args, **kwargs):
        result = super().profile(is_start,*args,**kwargs)
        if not is_start and len(self.um_records)>self.um_flushed:
            with (self.um_folder/"unified_packets.jsonl").open("a") as f:
                for row in self.um_records[self.um_flushed:]:
                    f.write(json.dumps(row,separators=(",",":"))+"\n")
            self.um_flushed = len(self.um_records)
        return result


class Clean(MeasuredPlacement, placed.Worker):
    pass


class PlacedEvents(MeasuredPlacement, NsightMarks, traced.ProtocolMixin, StageWorker, placed.Worker):
    pass


class PlacedPhysicalEvents(MeasuredPlacement, traced.PlacedPhysicalEvents):
    pass
