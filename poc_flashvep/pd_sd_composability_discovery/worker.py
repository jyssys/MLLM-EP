"""Read native cache placement and time phase boundaries on unmodified BF16 workers."""

import os
import time

import torch

from ..pd_resource_complementary_parallelism.kernel_worker import KernelActivityWorker


class ComposabilityWorker(KernelActivityWorker):
    def composability_start_v2_draft(self):
        speculator = self.model_runner.speculator
        if speculator is None or getattr(self, "_native_draft_probe", None):
            raise RuntimeError("A live V2 model-based speculator is required")
        original = speculator.propose
        events = []

        def propose(input_batch, *args, **kwargs):
            if len(events) >= 32000:
                return original(input_batch, *args, **kwargs)
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record()
            result = original(input_batch, *args, **kwargs)
            last.record()
            events.append((time.monotonic_ns(), input_batch.num_reqs, input_batch.num_tokens,
                           int(input_batch.is_prefilling_np[:input_batch.num_reqs].sum()),
                           kwargs.get("num_speculative_tokens"), first, last))
            return result

        self._native_draft_probe = original, events
        speculator.propose = propose
        return {"rank": self.rank}

    def composability_stop_v2_draft(self):
        torch.cuda.synchronize()
        original, events = self._native_draft_probe
        self.model_runner.speculator.propose = original
        del self._native_draft_probe
        return {"rank": self.rank, "truncated": len(events) >= 32000, "v2_draft": [
            {"ns": ns, "requests": reqs, "target_rows": rows, "prefilling_reqs": prefilling,
             "proposal_budget": width, "cuda_ms": first.elapsed_time(last)}
            for ns, reqs, rows, prefilling, width, first, last in events
        ]}

    def composability_start_light_engine(self):
        from . import engine_observer

        engine_observer.start(record_prefill_geometry=True)
        return {"rank": self.rank}

    def composability_stop_light_engine(self):
        from . import engine_observer

        return {"rank": self.rank, "light_engine": engine_observer.stop()}

    def composability_omit_dflash_query(self):
        """Isolate the producer's draft query pass while retaining its context KV."""
        from vllm.v1.spec_decode.dflash import DFlashProposer

        runner = self.model_runner
        transfer = runner.vllm_config.kv_transfer_config
        if not transfer or transfer.kv_role != "kv_producer" or not isinstance(runner.drafter, DFlashProposer):
            raise ValueError("The controlled intervention requires a native DFlash KV producer")

        def omit():
            if any(runner.requests[rid].sampling_params.max_tokens != 1 for rid in runner.input_batch.req_ids):
                raise RuntimeError("The intervention is limited to the internal one-token PD probe")
            return True

        self._study_context_only_dflash(omit, 0)
        return {"rank": self.rank, "retained": "native DFlash context KV projection and write"}

    def composability_skip_unused_dflash_queries(self):
        from vllm.v1.spec_decode.dflash import DFlashProposer

        runner = self.model_runner
        parallel = runner.vllm_config.parallel_config
        if runner.vllm_config.kv_transfer_config or not isinstance(runner.drafter, DFlashProposer):
            raise ValueError("The control requires an aggregated DFlash worker")
        if (parallel.data_parallel_size, parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 1, 1):
            raise ValueError("Batch-local query skipping requires an independent TP1 replica")
        width = runner.vllm_config.speculative_config.num_speculative_tokens
        self._study_context_only_dflash(runner._is_all_reqs_chunked_prefill, width)
        return {"rank": self.rank, "retained": "context projection on every iteration, full proposals for eligible rows"}

    def _study_context_only_dflash(self, omit, skipped_width):
        drafter = self.model_runner.drafter
        original = drafter.propose
        self._study_dflash_counts = {"query_skipped": 0, "query_executed": 0, "rows_kept_for_context_only": 0}

        def prepare_context(*, num_speculative_tokens, target_token_ids, target_positions,
                            target_hidden_states, next_token_ids, token_indices_to_sample,
                            common_attn_metadata, sampling_metadata, mm_embed_inputs=None,
                            num_rejected_tokens_gpu=None, slot_mappings=None):
            if not omit():
                self._study_dflash_counts["query_executed"] += 1
                return original(
                    num_speculative_tokens=num_speculative_tokens, target_token_ids=target_token_ids,
                    target_positions=target_positions, target_hidden_states=target_hidden_states,
                    next_token_ids=next_token_ids, token_indices_to_sample=token_indices_to_sample,
                    common_attn_metadata=common_attn_metadata, sampling_metadata=sampling_metadata,
                    mm_embed_inputs=mm_embed_inputs, num_rejected_tokens_gpu=num_rejected_tokens_gpu,
                    slot_mappings=slot_mappings,
                )
            if num_rejected_tokens_gpu is not None:
                raise RuntimeError("Context-only preparation received a verification row")
            self._study_dflash_counts["query_skipped"] += 1
            self._study_dflash_counts["rows_kept_for_context_only"] += target_token_ids.numel()
            drafter.num_speculative_tokens = num_speculative_tokens
            drafter._last_draft_probs = None
            hidden = drafter.model.combine_hidden_states(target_hidden_states)
            query_rows, _, _ = drafter.set_inputs_first_pass(
                target_token_ids, next_token_ids, target_positions, hidden, token_indices_to_sample,
                common_attn_metadata, num_rejected_tokens_gpu,
            )
            # Retain context KV at the original slots. The query results for
            # discarded samples have no consumer.
            drafter.build_model_inputs_first_pass(query_rows, query_rows, mm_embed_inputs)
            return next_token_ids.new_full((common_attn_metadata.batch_size(), skipped_width), -1, dtype=torch.int64)

        drafter.propose = prepare_context

    def composability_context_only_counts(self):
        return dict(self._study_dflash_counts)

    def composability_layout(self):
        from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        runner = self.model_runner
        resolve_layout = getattr(runner.cache_config, "get_resolved_kv_cache_layout", None)
        if resolve_layout is None:
            from vllm.v1.attention.backends.utils import get_kv_cache_layout

            resolve_layout = get_kv_cache_layout
        cache = runner.kv_cache_config
        target = {p.data_ptr(): p.numel() * p.element_size() for p in runner.get_model().parameters()}
        draft = {}
        speculator = getattr(runner, "speculator", getattr(runner, "drafter", None))
        if model := getattr(speculator, "model", None):
            draft = {p.data_ptr(): p.numel() * p.element_size() for p in model.parameters()
                     if p.data_ptr() not in target}
        connector = get_kv_transfer_group() if has_kv_transfer_group() else None
        packed = runner.cross_layers_kv_cache if hasattr(runner, "cross_layers_kv_cache") else None
        transfer_worker = getattr(connector, "connector_worker", None)
        cache_is_packed = packed is not None or getattr(transfer_worker, "_has_packed_cache", False)
        storage = [tensor.untyped_storage() for tensor in runner.kv_caches]
        physical_cache = {region.data_ptr(): region.nbytes() for region in storage}
        effective_tokens, _ = get_kv_cache_capacity(runner.vllm_config, cache)
        schedule = runner.vllm_config.scheduler_config
        spec = runner.vllm_config.speculative_config
        return {
            "rank": self.rank, "graph_mode": str(runner.compilation_config.cudagraph_mode),
            "use_async_scheduling": schedule.async_scheduling, "kv_layout": resolve_layout(),
            "packed_allocated": cache_is_packed,
            "packed_shape": list(packed.shape) if packed is not None else None,
            "connector": type(connector).__name__ if connector else None,
            "cache_num_blocks": cache.num_blocks, "target_parameter_bytes": sum(target.values()),
            "extra_draft_parameter_bytes": sum(draft.values()),
            "allocated_cache_bytes": sum(physical_cache.values()),
            "effective_cache_tokens": effective_tokens,
            "configured_batch_tokens": schedule.max_num_batched_tokens,
            "scheduled_target_tokens": schedule.max_num_scheduled_tokens or schedule.max_num_batched_tokens,
            "configured_speculative_tokens": spec.num_speculative_tokens if spec else 0,
            "dynamic_verification": spec.num_speculative_tokens_per_batch_size if spec else None,
            "adaptive_verification": getattr(spec, "enable_adaptive_verification", False),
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
        stride = int(os.environ.get("ELASTIC_SCOPE_STRIDE", "1"))
        steps = 0

        def capturing():
            return stride == 1 or steps % stride == 0

        def install(obj, attribute, label):
            original = getattr(obj, attribute)

            def measured(*args, **kwargs):
                if not capturing() or len(events) >= limit:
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
            nonlocal steps
            steps += 1
            if not capturing():
                return execute(scheduled)
            active.clear()
            draft_slots = scheduled.scheduled_spec_decode_tokens.values()
            active.update(queries=scheduled.total_num_scheduled_tokens,
                          iteration=engine_observer.iteration(scheduled),
                          rows=dict(scheduled.num_scheduled_tokens),
                          valid_proposals=sum(token >= 0 for slots in draft_slots for token in slots),
                          reserved_slots=sum(map(len, draft_slots)))
            return execute(scheduled)

        originals.append((self, "execute_model", execute))
        self.execute_model = batch
        prepare = runner._prepare_inputs

        def prepared(*args, **kwargs):
            indices, metadata = prepare(*args, **kwargs)
            if not capturing():
                return indices, metadata
            active["verifier_draft_rows"] = sum(metadata.num_draft_tokens) if metadata else 0
            active["prefill_rows"] = {
                rid: min(rows, len(request.prompt_token_ids) - request.num_computed_tokens)
                for rid, rows in active["rows"].items()
                if (request := runner.requests[rid]).prompt_token_ids is not None
                and request.num_computed_tokens < len(request.prompt_token_ids)
            }
            active["unfinished_prefills"] = [
                rid for rid, rows in active["prefill_rows"].items()
                if runner.requests[rid].num_computed_tokens + rows < len(runner.requests[rid].prompt_token_ids)
            ]
            return indices, metadata

        originals.append((runner, "_prepare_inputs", prepare))
        runner._prepare_inputs = prepared
        choose = runner._determine_batch_execution_and_padding

        def layout(*args, **kwargs):
            outcome = choose(*args, **kwargs)
            if not capturing():
                return outcome
            mode, batch_shape = outcome[:2]
            active.update(graph=mode.name, padded_queries=batch_shape.num_tokens)
            return outcome

        originals.append((runner, "_determine_batch_execution_and_padding", choose))
        runner._determine_batch_execution_and_padding = layout
        install(runner, "_model_forward", "target")
        install(runner, "_sample", "sample")
        install(runner, "propose_draft_token_ids", "draft")
        draft_model = getattr(getattr(runner, "drafter", None), "model", None)
        if hasattr(draft_model, "combine_hidden_states"):
            install(draft_model, "combine_hidden_states", "draft_feature_fusion")
        if hasattr(draft_model, "precompute_and_store_context_kv"):
            install(draft_model, "precompute_and_store_context_kv", "context_kv_projection")
        self._composition_hooks, self._composition_events, self._composition_limit = originals, events, limit
        self._composition_stride = stride
        if stride == 1:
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
                "engine": engine_observer.stop(), "kernel_activity": capture, "sample_stride": self._composition_stride}
