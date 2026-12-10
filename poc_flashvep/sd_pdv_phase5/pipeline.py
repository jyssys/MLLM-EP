"""Two-batch Native V2 overlap with a separate Draft submission thread."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
import logging

import torch

from ..sd_pdv_phase3 import runtime as base
from ..sd_pdv_phase3.mailbox import Job
from ..sd_pdv_phase3.thread_context import isolate


LOG = logging.getLogger(__name__)
FIELDS = ("input_ids", "positions", "idx_mapping", "query_start_loc", "seq_lens")


def payload_for(batch, hidden, aux, sampled, rejected, last, next_tokens,
                temperature, seeds, feature_mode):
    """Match Phase II's native-proposer input contract before Target reuse."""
    values = {name:getattr(batch,name) for name in FIELDS}
    values.update(rejected=rejected,last=last,temp=temperature,seeds=seeds,
                  sampled=sampled,next=next_tokens)
    values.update({f"aux{i}":tensor for i,tensor in enumerate(aux or ())})
    if not aux or feature_mode == "full_payload":
        values["final"] = hidden
    return values


class FrozenPeer:
    def __init__(self, data, nbytes):
        self.data, self.nbytes = data, nbytes

    def copy(self, tensors):
        if self.data.keys() != tensors.keys() or any(
                self.data[k].shape != v.shape or self.data[k].dtype != v.dtype
                for k,v in tensors.items()):
            raise RuntimeError("Frozen Draft input does not match the Native contract.")
        return self.data, self.nbytes


class ThreadedRunner(base.AsyncRunner):
    def __init__(self, config, target):
        super().__init__(config, target)
        draft = self.speculator
        if draft.method not in ("eagle3", "dflash") or not self.sd3_ring:
            raise ValueError("Use the registered EAGLE3/DFlash packed-ring configuration.")
        current = draft.propose
        native_propose = current.__wrapped__
        override = isolate()
        self.sd5_result_stream = torch.cuda.Stream(target)
        self.sd3_executor = ThreadPoolExecutor(1, thread_name_prefix="sd5-draft")

        @contextmanager
        def thread_scope():
            with override(draft.draft_workspace), torch.cuda.device(draft.device), \
                 torch.cuda.stream(draft.draft_stream):
                yield

        # Use the same thread-local scope for Target-side Draft page updates.
        draft.draft_scope = thread_scope

        @torch.inference_mode()
        def launch(ready, frozen, shape, args, kwargs):
            marker = self.sd3_draft_marker(shape) if self.sd3_draft_marker else nullcontext()
            with torch.cuda.device(target), torch.cuda.stream(self.sd5_result_stream), marker:
                # This event was recorded after the packed input reached the Draft GPU.
                draft.draft_stream.wait_event(ready)
                original = draft.peer
                draft.peer = frozen
                try:
                    tokens = native_propose(*args, **kwargs)
                finally:
                    draft.peer = original
                return tokens, self.sd5_result_stream.record_event()

        @wraps(native_propose)
        def submit(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                   aux_hidden_states, num_sampled, num_rejected, last_sampled,
                   next_prefill_tokens, temperature, seeds, **kwargs):
            batch, hidden, aux = input_batch,last_hidden_states,aux_hidden_states
            sampled, rejected, last = num_sampled,num_rejected,last_sampled
            next_tokens = next_prefill_tokens
            if not self.sd3_enabled or kwargs.get("dummy_run") or kwargs.get("is_profile"):
                return current(batch,attn_metadata,slot_mappings,hidden,aux,sampled,rejected,last,
                               next_tokens,temperature,seeds,**kwargs)
            if batch.has_structured_output_reqs or kwargs.get("mm_inputs") is not None:
                raise RuntimeError("The two-batch port supports text-only Greedy requests.")
            if len(self.sd3.jobs) >= self.sd3.limit:
                raise RuntimeError("No free Draft ring slot.")
            data = payload_for(batch,hidden,aux,sampled,rejected,last,next_tokens,
                               temperature,seeds,draft.feature_mode)
            slot = self.sd3_ring[self.sd3.submitted % self.sd3.limit]
            indices = batch.idx_mapping.clone()
            with torch.cuda.stream(self.transfer_stream):
                copied, size = slot.copy(data)
                ready = self.transfer_stream.record_event()

            # Draft work may execute after the next Target forward. Own the
            # host metadata and use only the private tensor views.
            cpu_fields = {}
            for field in ("idx_mapping_np","num_scheduled_tokens","query_start_loc_np",
                          "is_prefilling_np","prefill_runs_as_decode_np","max_seq_len_np"):
                value = getattr(batch,field,None)
                if value is not None:
                    cpu_fields[field] = value.copy()
            upper = batch.seq_lens_cpu_upper_bound
            if upper is not None:
                cpu_fields["seq_lens_cpu_upper_bound"] = upper.clone()
            batch = replace(batch,req_ids=list(batch.req_ids),**cpu_fields,
                            **{key:copied[key] for key in FIELDS})
            shape = dict(req=list(batch.req_ids),
                         tokens=batch.num_scheduled_tokens.tolist(),
                         proposals=batch.num_draft_tokens,
                         counts=[int(batch.is_prefilling_np.sum()),0,0])
            aux = [copied[f"aux{i}"] for i in range(len(aux or ()))] or None
            args = (batch,None,None,copied.get("final"),aux,copied["sampled"],
                    copied["rejected"],copied["last"],copied["next"],copied["temp"],copied["seeds"])
            done = base.FutureFence(self.sd3_executor.submit(
                launch,ready,FrozenPeer(copied,size),shape,args,kwargs))
            self.sd3.push(Job(tuple(batch.req_ids),
                             kwargs.get("num_speculative_tokens") or self.num_speculative_steps,
                             done,None,indices,(copied,ready)))
            if self.sd3.submitted in (1,64) or self.sd3.submitted % 2048 == 0:
                LOG.warning("SD5 packed threaded batches=%d published=%d outstanding_max=%d",
                            self.sd3.submitted,self.sd3.published,self.sd3.high_water)
            return self.req_states.draft_tokens.new_full(
                (batch.num_reqs,self.num_speculative_steps),-1)

        draft.propose = submit


class ThreadedWorker:
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("Use Native V2 for the two-batch port.")
        return ThreadedRunner(self.vllm_config,self.device)

    def shutdown(self):
        runner = getattr(self,"model_runner",None)
        if runner is not None and hasattr(runner,"sd5_result_stream"):
            runner.sd3_executor.shutdown(wait=True)
            runner.sd5_result_stream.synchronize()
        return super().shutdown()


class Worker(ThreadedWorker,base.Worker):
    pass


class ProfiledWorker(ThreadedWorker,base.ProfiledWorker):
    pass
