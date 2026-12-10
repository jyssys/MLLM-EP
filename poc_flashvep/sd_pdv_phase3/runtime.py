"""A single Native V2 Target runner with a bounded independent Draft stream."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
import logging
import os
from threading import Lock
from time import monotonic_ns

import torch

from ..sd_pdv_motivation_discovery.stages import Worker as StageWorker
from ..sd_pdv_phase2.placement import PlacedRunner, Worker as PlacementWorker
from ..sd_pdv_phase2.trace import TraceMixin
from .mailbox import Job, Mailbox
from .thread_context import isolate

LOG = logging.getLogger(__name__)
RUNNER = None  # UniProc worker and scheduler are in the same EngineCore process.


class PackedRingSlot:
    """One retained peer buffer. Capture on Target compute; transfer on its auxiliary stream."""

    def __init__(self, source, dest, compute, transfer):
        self.source, self.dest = source, dest
        self.compute, self.transfer = compute, transfer
        self.capacity = 0

    def copy(self, tensors):
        offsets = {}
        length = 0
        for name, tensor in tensors.items():
            length = (length + 15) & ~15
            offsets[name] = length
            length += tensor.nbytes
        if length > self.capacity:
            self.capacity = 1 << max(12, (length - 1).bit_length())
            # Each ring slot is reused only after its previous event completes.
            with torch.cuda.stream(self.compute):
                self.src = torch.empty(self.capacity, dtype=torch.uint8, device=self.source)
            self.dst = torch.empty(self.capacity, dtype=torch.uint8, device=self.dest)

        def view(packed, name, tensor):
            start = offsets[name]
            return packed[start:start+tensor.nbytes].view(tensor.dtype).view(tensor.shape)

        with torch.cuda.stream(self.compute):
            torch._foreach_copy_([view(self.src, k, t) for k, t in tensors.items()],
                                 list(tensors.values()), non_blocking=True)
        self.transfer.wait_stream(self.compute)
        self.dst[:length].copy_(self.src[:length], non_blocking=True)
        return {k:view(self.dst, k, t) for k, t in tensors.items()}, length


class FutureFence:
    """Draft CPU submission must complete before testing its device event."""

    def __init__(self, future):
        self.future = future

    def query(self):
        return self.future.done() and self.future.result()[1].query()

    def synchronize(self):
        self.future.result()[1].synchronize()

    def tokens(self):
        return self.future.result()[0]


class AsyncRunner(PlacedRunner):
    def __init__(self, config, target):
        super().__init__(config, target)
        if (config.kv_transfer_config is not None or config.model_config.is_multimodal_model
                or self.speculative_config.uses_dynamic_speculative_decoding()):
            raise ValueError("This pipeline requires TP1 text-only Greedy, static K and no KV connector")
        global RUNNER
        if RUNNER is not None:
            raise RuntimeError("One Target runner per EngineCore process is required")
        RUNNER = self
        self.sd3_enabled = False
        self.sd3 = Mailbox(int(os.environ.get("SD3_PENDING_BATCHES", "2")))
        self.transfer_stream = torch.cuda.Stream(target)
        transport = os.environ.get("SD3_TRANSPORT", "snapshot")
        if transport not in ("snapshot", "ring", "threaded"):
            raise ValueError("Unknown SD3 transport")
        self.sd3_ring = [
            PackedRingSlot(target, self.speculator.device, self.main_stream, self.transfer_stream)
            for _ in range(self.sd3.limit)
        ] if transport == "ring" else None
        self.sd3_executor = None
        self.sd3_draft_marker = None
        if "SD3_DRAFT_GRAPH_SHAPES" in os.environ:
            from .draft_graph import install
            install(self.speculator)
        if transport == "threaded":
            if config.parallel_config.enable_dbo or self.speculator.method != "draft_model":
                raise ValueError("The threaded path needs Independent Draft and no DBO")
            override = isolate()
            drafter = self.speculator

            @contextmanager
            def draft_scope():
                with override(drafter.draft_workspace), torch.cuda.device(drafter.device), \
                     torch.cuda.stream(drafter.draft_stream):
                    yield

            drafter.draft_scope = draft_scope
            self.sd3_executor = ThreadPoolExecutor(1, thread_name_prefix="sd3-draft")
        proposer = self.speculator.propose

        @torch.inference_mode()
        def launch(batch, hidden, aux, sampled, rejected, last, next_tokens, temperature, seeds,
                   kwargs, source_ready=None, shape=None, peer=None):
            marker = (self.sd3_draft_marker(shape) if shape is not None
                      and self.sd3_draft_marker is not None else nullcontext())
            with marker, torch.cuda.stream(self.transfer_stream):
                original_peer = self.speculator.peer
                if peer is not None:
                    self.speculator.peer = peer
                elif source_ready is None:
                    self.transfer_stream.wait_stream(self.main_stream)
                else:
                    self.transfer_stream.wait_event(source_ready)
                try:
                    # Cross-device copy reverse waits go on this stream, not Target compute.
                    tokens = proposer(batch, None, None, hidden, aux, sampled, rejected,
                                      last, next_tokens, temperature, seeds, **kwargs)
                finally:
                    self.speculator.peer = original_peer
                return tokens, self.transfer_stream.record_event()

        @wraps(proposer)
        def deferred(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                     aux_hidden_states, num_sampled, num_rejected, last_sampled,
                     next_prefill_tokens, temperature, seeds, **kwargs):
            batch, hidden, aux = input_batch, last_hidden_states, aux_hidden_states
            sampled, rejected, last = num_sampled, num_rejected, last_sampled
            next_tokens = next_prefill_tokens
            if not self.sd3_enabled or kwargs.get("dummy_run") or kwargs.get("is_profile"):
                return proposer(batch, attn_metadata, slot_mappings, hidden, aux, sampled, rejected,
                                last, next_tokens, temperature, seeds, **kwargs)
            if batch.has_structured_output_reqs or kwargs.get("mm_inputs") is not None:
                raise RuntimeError("SD3 does not validate structured or multimodal proposals")
            if self.sd3_ring is None:
                fields = ("input_ids", "positions", "idx_mapping", "query_start_loc", "seq_lens")
                # Keep private accelerator storage across the next Target step.
                frozen = {k: getattr(batch, k).clone() for k in fields}
                batch = replace(batch, **frozen)
                indices = frozen["idx_mapping"]
                rejected, last = rejected.clone(), last.clone()
                temperature, seeds = temperature.clone(), seeds.clone()
                if self.speculator.method != "draft_model":
                    sampled, next_tokens = sampled.clone(), next_tokens.clone()
                    aux = [x.clone() for x in aux] if aux is not None else None
                    hidden = (hidden.clone()
                              if hidden is not None and
                              (not aux or self.speculator.feature_mode == "full_payload") else None)
                else:
                    sampled = next_tokens = hidden = aux = None
                keepalive = (frozen, sampled, rejected, last, next_tokens,
                             temperature, seeds, hidden, aux)
            else:
                # Pack native source tensors directly into this free ring slot
                # on the Target compute stream. Keep just the publication indices.
                indices = batch.idx_mapping.clone()
                keepalive = ()
            args = (batch,hidden,aux,sampled,rejected,last,next_tokens,temperature,seeds,kwargs)
            if self.sd3_executor is None:
                peer = self.sd3_ring[self.sd3.submitted % self.sd3.limit] if self.sd3_ring else None
                tokens, done = launch(*args, peer=peer)
            else:
                # Record the exact producer prefix before a later Target
                # iteration can append work to the same compute stream.
                event = self.main_stream.record_event()
                shape = dict(req=list(batch.req_ids), tokens=[int(x) for x in batch.num_scheduled_tokens],
                             proposals=batch.num_draft_tokens, counts=[
                                 int(batch.is_prefilling_np.sum()),
                                 0, 0,
                             ])
                tokens = None
                done = FutureFence(self.sd3_executor.submit(launch, *args,
                                                            source_ready=event, shape=shape))
            self.sd3.push(Job(tuple(batch.req_ids),
                              kwargs.get("num_speculative_tokens") or self.num_speculative_steps,
                              done, tokens, indices, keepalive))
            if self.sd3.submitted in (1, 64) or self.sd3.submitted % 2048 == 0:
                LOG.warning("SD3 pipeline submitted=%d published=%d detached=%d outstanding_max=%d",
                            self.sd3.submitted, self.sd3.published, self.sd3.cancelled,
                            self.sd3.high_water)
            # Preserve the Native sample step's return contract. No request will
            # consume this placeholder before its real proposal is published.
            return self.req_states.draft_tokens.new_full(
                (batch.num_reqs, self.num_speculative_steps), -1)

        self.speculator.propose = deferred

    def take_draft_token_ids(self):
        # The pinned V2 worker uses device token rows for unconstrained outputs.
        # The scheduler publishes their lengths only after the corresponding event.
        return None if self.sd3_enabled else super().take_draft_token_ids()

    @torch.inference_mode()
    def publish(self, job):
        if not job.live:
            return
        # Execute outside the proposer on the one stream owning Target state.
        # No other request can reuse one of these rows before its event.
        with torch.cuda.stream(self.main_stream):
            indices, tokens = job.indices, job.result
            if tokens is None:
                tokens = job.event.tokens()
            indices.record_stream(self.main_stream)
            tokens.record_stream(self.main_stream)
            if len(job.live) != len(job.ids):
                rows = torch.tensor([i for i, rid in enumerate(job.ids) if rid in job.live],
                                    dtype=torch.int64, device="cpu", pin_memory=True)
                rows = rows.to(self.device, non_blocking=True)
                indices = indices.index_select(0, rows)
                tokens = tokens.index_select(0, rows)
            self.req_states.draft_tokens.index_copy_(
                0, indices.long(), tokens.to(self.req_states.draft_tokens.dtype))


class Worker(PlacementWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("SD3 requires Native V2")
        return AsyncRunner(self.vllm_config, self.device)

    def shutdown(self):
        runner = getattr(self, "model_runner", None)
        executor = getattr(runner,"sd3_executor",None)
        if executor is not None:
            executor.shutdown(wait=True)
            runner.transfer_stream.synchronize()
        return super().shutdown()


class ProfiledWorker(TraceMixin, StageWorker, Worker):
    _sd3_range_guard = Lock()

    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        self.model_runner.sd3_draft_marker = self._sd3_draft_range

    @contextmanager
    def _sd3_draft_range(self, shape):
        label = ("D_INIT" if shape["counts"][0] == len(shape["req"]) else
                 "D_MIX" if shape["counts"][0] else "D")
        with self._sdp_range(label, shape):
            yield

    @contextmanager
    def _sdp_range(self, label, shape=None):
        activity = self._sdp_activity
        if activity is None:
            with torch.cuda.nvtx.range("SD." + label):
                yield None
            return
        with self._sd3_range_guard:
            ident = len(self._sdp_ranges) + 1
            row = dict(id=ident,label=label,start_ns=monotonic_ns(),
                       shape=(shape if shape is not None else self._sdp_shape)
                       if label.startswith("D") else None)
            self._sdp_ranges.append(row)
        if activity.sd_mark(ident):
            raise RuntimeError("Cannot mark SD3 CUPTI range")
        try:
            yield row
        finally:
            row["end_ns"] = monotonic_ns()
            if activity.sd_pop():
                raise RuntimeError("Cannot unmark SD3 CUPTI range")

    def profile(self, is_start=True, *args, **kwargs):
        pool = getattr(self.model_runner, "sd3_executor", None)
        if not is_start and self._sd2_pending_capture is not None and pool is not None:
            pool.submit(lambda: None).result()
        return super().profile(is_start,*args,**kwargs)


class TimelineWorker(StageWorker, Worker):
    """NVTX markers for diagnostic Nsight capture."""
