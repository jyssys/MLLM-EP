"""Read native cache placement and time phase boundaries on unmodified BF16 workers."""

import os
import time

import torch

from ..pd_resource_complementary_parallelism.kernel_worker import KernelActivityWorker


class ComposabilityWorker(KernelActivityWorker):
    def composability_omit_dflash_query(self):
        """Isolate the producer's draft query pass while retaining its context KV."""
        from vllm.v1.spec_decode.dflash import DFlashProposer

        runner = self.model_runner
        transfer = runner.vllm_config.kv_transfer_config
        if not transfer or transfer.kv_role != "kv_producer" or not isinstance(runner.drafter, DFlashProposer):
            raise ValueError("The controlled intervention requires a native DFlash KV producer")
        drafter = runner.drafter

        def prepare_context(*, num_speculative_tokens, target_token_ids, target_positions,
                            target_hidden_states, next_token_ids, token_indices_to_sample,
                            common_attn_metadata, sampling_metadata, mm_embed_inputs=None,
                            num_rejected_tokens_gpu=None, slot_mappings=None):
            if any(runner.requests[rid].sampling_params.max_tokens != 1 for rid in runner.input_batch.req_ids):
                raise RuntimeError("The intervention is limited to the internal one-token PD probe")
            if num_rejected_tokens_gpu is not None:
                raise RuntimeError("Producer-only replay unexpectedly scheduled a verification step")
            drafter.num_speculative_tokens = num_speculative_tokens
            drafter._last_draft_probs = None
            hidden = drafter.model.combine_hidden_states(target_hidden_states)
            query_rows, _, _ = drafter.set_inputs_first_pass(
                target_token_ids, next_token_ids, target_positions, hidden, token_indices_to_sample,
                common_attn_metadata, num_rejected_tokens_gpu,
            )
            # This native hook writes exactly the context K/V selected by the
            # original slot mapping. The subsequent query forward is optional
            # for this internal probe, since D generates its own proposals.
            drafter.build_model_inputs_first_pass(query_rows, query_rows, mm_embed_inputs)
            return next_token_ids.new_empty((common_attn_metadata.batch_size(), 0), dtype=torch.int64)

        drafter.propose = prepare_context
        return {"rank": self.rank, "retained": "native DFlash context KV projection and write"}

    def composability_layout(self):
        from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
        from vllm.v1.attention.backends.utils import get_kv_cache_layout
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        cache = runner.kv_cache_config
        target = {p.data_ptr(): p.numel() * p.element_size() for p in runner.get_model().parameters()}
        draft = {}
        if model := getattr(getattr(runner, "drafter", None), "model", None):
            draft = {p.data_ptr(): p.numel() * p.element_size() for p in model.parameters()
                     if p.data_ptr() not in target}
        connector = get_kv_transfer_group() if has_kv_transfer_group() else None
        packed = runner.cross_layers_kv_cache if hasattr(runner, "cross_layers_kv_cache") else None
        storage = [tensor.untyped_storage() for tensor in runner.kv_caches]
        physical_cache = {region.data_ptr(): region.nbytes() for region in storage}
        effective_tokens, _ = get_kv_cache_capacity(runner.vllm_config, cache)
        schedule = runner.vllm_config.scheduler_config
        return {
            "rank": self.rank, "graph_mode": str(runner.compilation_config.cudagraph_mode),
            "use_async_scheduling": runner.use_async_scheduling, "kv_layout": get_kv_cache_layout(),
            "packed_allocated": packed is not None,
            "packed_shape": list(packed.shape) if packed is not None else None,
            "connector": type(connector).__name__ if connector else None,
            "cache_num_blocks": cache.num_blocks, "target_parameter_bytes": sum(target.values()),
            "extra_draft_parameter_bytes": sum(draft.values()),
            "allocated_cache_bytes": sum(physical_cache.values()),
            "effective_cache_tokens": effective_tokens,
            "configured_batch_tokens": schedule.max_num_batched_tokens,
            "scheduled_target_tokens": schedule.max_num_scheduled_tokens or schedule.max_num_batched_tokens,
            "cache_groups": [
                {"class": type(g.kv_cache_spec).__name__, "layers": list(g.layer_names),
                 "block_tokens": g.kv_cache_spec.block_size, "page_bytes_per_layer": g.kv_cache_spec.page_size_bytes}
                for g in cache.kv_cache_groups
            ],
            "backends": sorted({g.backend.get_name() for attention_group in runner.attn_groups for g in attention_group}),
        }

    def composability_start(self):
        from . import engine_observer

        if getattr(self, "_composition_hooks", None):
            raise RuntimeError("The worker observer is already active")
        torch.cuda.synchronize()
        runner = self.model_runner
        events, originals = [], []
        active = {}
        limit = 48000

        def install(obj, attribute, label):
            original = getattr(obj, attribute)

            def measured(*args, **kwargs):
                if len(events) >= limit:
                    return original(*args, **kwargs)
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                started = time.monotonic_ns()
                begin.record()
                result = original(*args, **kwargs)
                end.record()
                details = {}
                if label == "target" and isinstance(result, tuple) and len(result) == 2:
                    aux = result[-1]
                    if isinstance(aux, (list, tuple)):
                        details["materialized_aux_bytes"] = sum(
                            tensor.numel() * tensor.element_size() for tensor in aux if isinstance(tensor, torch.Tensor)
                        )
                events.append((label, started, time.monotonic_ns(), dict(active) | details, begin, end))
                return result

            originals.append((obj, attribute, original))
            setattr(obj, attribute, measured)

        execute = self.execute_model

        def batch(scheduled):
            active.clear()
            draft_slots = scheduled.scheduled_spec_decode_tokens.values()
            active.update(queries=scheduled.total_num_scheduled_tokens,
                          rows=dict(scheduled.num_scheduled_tokens),
                          valid_proposals=sum(token >= 0 for slots in draft_slots for token in slots),
                          reserved_slots=sum(map(len, draft_slots)))
            return execute(scheduled)

        originals.append((self, "execute_model", execute))
        self.execute_model = batch
        prepare = runner._prepare_inputs

        def prepared(*args, **kwargs):
            indices, metadata = prepare(*args, **kwargs)
            active["verifier_draft_rows"] = sum(metadata.num_draft_tokens) if metadata else 0
            return indices, metadata

        originals.append((runner, "_prepare_inputs", prepare))
        runner._prepare_inputs = prepared
        install(runner, "_model_forward", "target")
        install(runner, "_sample", "sample")
        install(runner, "propose_draft_token_ids", "draft")
        draft_model = getattr(getattr(runner, "drafter", None), "model", None)
        if hasattr(draft_model, "precompute_and_store_context_kv"):
            install(draft_model, "precompute_and_store_context_kv", "context_kv_projection")
        self._composition_hooks, self._composition_events, self._composition_limit = originals, events, limit
        engine_observer.start()
        if "PD_ACTIVITY_LIBRARY" in os.environ:
            self.study_activity_start()
        return {"rank": self.rank}

    def composability_stop(self):
        from . import engine_observer

        torch.cuda.synchronize()
        capture = self.study_activity_stop() if "PD_ACTIVITY_LIBRARY" in os.environ else None
        for obj, attribute, original in self._composition_hooks:
            setattr(obj, attribute, original)
        events = [{"phase": label, "start_ns": start, "return_ns": end, "cuda_ms": first.elapsed_time(last), **record}
                  for label, start, end, record, first, last in self._composition_events]
        self._composition_hooks, self._composition_events = [], []
        return {"rank": self.rank, "events": events, "truncated": len(events) >= self._composition_limit,
                "engine": engine_observer.stop(), "kernel_activity": capture}
