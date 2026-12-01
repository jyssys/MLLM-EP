"""Measure prefill and verification using the native V1 target runner."""

from contextlib import contextmanager
from hashlib import sha256
import json
from math import ceil
import os
import time

import torch
from vllm import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

from ..pd_sd_composability_discovery.worker import ComposabilityWorker


def prompt_key(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def schedule(new, cached, queries, drafts, finished=()):
    if cached:
        ids, positions, outputs = map(list, zip(*cached, strict=True))
        persistent = CachedRequestData(
            req_ids=ids, resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
            new_block_ids=[None] * len(ids), num_computed_tokens=positions,
            num_output_tokens=outputs,
        )
    else:
        persistent = CachedRequestData.make_empty()
    return SchedulerOutput(
        scheduled_new_reqs=new, scheduled_cached_reqs=persistent,
        num_scheduled_tokens=queries, total_num_scheduled_tokens=sum(queries.values()),
        scheduled_spec_decode_tokens=drafts, scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0], finished_req_ids=set(finished), free_encoder_mm_hashes=[],
    )


def execute(runner, batch):
    runner.execute_model(batch)
    state, runner.execute_model_state = runner.execute_model_state, None
    if state is None:
        raise RuntimeError("Native V1 did not return a target state")
    return state


class MixedWorker(ComposabilityWorker):
    def mixed_capture_proposals(self):
        runner = self.model_runner
        if runner.use_async_scheduling:
            raise RuntimeError("Proposal capture uses the synchronous native worker")
        first = {}
        original = runner._copy_draft_token_ids_to_cpu

        def copy(scheduled, *args, **kwargs):
            answer = original(scheduled, *args, **kwargs)
            if kwargs.get("zeros_only") or not runner._draft_token_req_ids:
                return answer
            completed = {
                rid: req.prompt_token_ids
                for rid in runner._draft_token_req_ids
                if (req := runner.requests[rid]).num_computed_tokens < len(req.prompt_token_ids)
                and req.num_computed_tokens + scheduled.num_scheduled_tokens[rid] == len(req.prompt_token_ids)
            }
            if completed:
                drafts = runner.take_draft_token_ids()
                for rid, tokens in zip(drafts.req_ids, drafts.draft_token_ids, strict=True):
                    if rid in completed:
                        first[prompt_key(completed[rid])] = tokens
            return answer

        self._mixed_capture = first, original
        runner._copy_draft_token_ids_to_cpu = copy
        return True

    def mixed_finish_capture(self):
        first, original = self._mixed_capture
        self.model_runner._copy_draft_token_ids_to_cpu = original
        del self._mixed_capture
        return first

    def mixed_clear(self):
        runner = self.model_runner
        runner._update_states(schedule([], [], {}, {}, finished=runner.requests))

    @torch.inference_mode()
    def mixed_prepare(self, prefill, prefill_at, decode_rows):
        runner = self.model_runner
        groups = runner.kv_cache_config.kv_cache_groups
        if runner.use_async_scheduling or len(groups) != 1:
            raise RuntimeError("The matched replay requires synchronous V1 with one full-attention page group")
        self.mixed_clear()
        params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
        cursor = 1
        grain = groups[0].kv_cache_spec.block_size
        stage_cap = min(8192, runner.scheduler_config.max_num_batched_tokens)
        seed_check, seconds = [], []
        samples = [("prefill", prefill, prefill_at, None, [])]
        samples += [
            (f"decode-{i}", row["prompt"], len(row["prompt"]), row["seed"], row["draft"])
            for i, row in enumerate(decode_rows)
        ]
        self._mixed_requests = {}
        for rid, tokens, context, seed, draft in samples:
            pages = ceil((len(tokens) + len(draft) + 1) / grain)
            if cursor + pages > runner.kv_cache_config.num_blocks:
                raise ValueError("Actual resident KV does not fit")
            table = (list(range(cursor, cursor + pages)),)
            cursor += pages
            entry = NewRequestData(rid, tokens, [], params, None, table, 0, None)
            for offset in range(0, context, stage_cap):
                cached = [(rid, offset, 0)] if offset else []
                query = min(stage_cap, context - offset)
                begin = time.monotonic()
                state = execute(runner, schedule([entry] if offset == 0 else [], cached, {rid: query}, {}))
                torch.cuda.synchronize()
                seconds.append(time.monotonic() - begin)
            if seed is not None:
                top, indices = state.logits[-1].float().topk(2)
                seed_check.append({
                    "request": rid, "native_seed": seed, "replayed_seed": int(indices[0]),
                    "top1_top2_margin": float(top[0] - top[1]),
                })
                runner.input_batch.remove_request(rid)
                runner.requests[rid].output_token_ids[:] = [seed]
            self._mixed_requests[rid] = context, draft
        return {"resident_pages": cursor - 1, "seed_check": seed_check, "prefill_wall_s": seconds}

    def _mixed_batch(self, p_rows, requests, q_rows):
        cached, queries, drafts = [], {}, {}
        if p_rows:
            cached.append(("prefill", self._mixed_requests["prefill"][0], 0))
            queries["prefill"] = p_rows
        for i in range(requests):
            rid = f"decode-{i}"
            context, proposal = self._mixed_requests[rid]
            if q_rows > len(proposal) + 1:
                raise ValueError("Requested verification requires more real draft tokens")
            cached.append((rid, context, 1))
            queries[rid] = q_rows
            if q_rows > 1:
                drafts[rid] = proposal[:q_rows - 1]
        return schedule([], cached, queries, drafts)

    @contextmanager
    def _mixed_observe(self, phases, operators=False):
        runner = self.model_runner
        original, choose = runner._model_forward, runner._determine_batch_execution_and_padding
        shape, hooks, begins = {}, [], {}

        def timed(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            outcome = original(*args, **kwargs)
            end.record()
            phases["forward"] = begin, end
            return outcome

        def choose_and_record(*args, **kwargs):
            output = choose(*args, **kwargs)
            mode, batch = output[:2]
            shape.update(graph=mode.name, padded_rows=batch.num_tokens, uniform=batch.uniform)
            return output

        def attach(module, key):
            def start(_module, _inputs):
                begins[key] = torch.cuda.Event(enable_timing=True)
                begins[key].record()

            def stop(_module, _inputs, _outputs):
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                phases[key] = begins.pop(key), end

            hooks.extend((module.register_forward_pre_hook(start), module.register_forward_hook(stop)))

        if operators:
            layers = list(runner.get_model().model.layers)
            for i in (0, len(layers) // 2, len(layers) - 1):
                layer = layers[i]
                components = {"qkv": layer.self_attn.qkv_proj, "attention": layer.self_attn.attn,
                              "output": layer.self_attn.o_proj, "ffn": layer.mlp}
                if hasattr(layer.mlp, "experts"):
                    components.update(router=layer.mlp.gate, experts=layer.mlp.experts)
                for name, module in components.items():
                    attach(module, f"{i}:{name}")
        runner._model_forward, runner._determine_batch_execution_and_padding = timed, choose_and_record
        try:
            yield shape
        finally:
            runner._model_forward, runner._determine_batch_execution_and_padding = original, choose
            for hook in hooks:
                hook.remove()

    @torch.inference_mode()
    def mixed_measure(self, cycles, operators=False):
        runner = self.model_runner
        if operators and runner.compilation_config.cudagraph_mode.has_full_cudagraphs():
            raise ValueError("Layer operator events require the eager control")
        result = []
        phases = {}
        with self._mixed_observe(phases, operators) as shape:
            for cycle in cycles:
                timings = {}
                for name, p_rows, requests, q_rows in cycle:
                    phases.clear()
                    batch = self._mixed_batch(p_rows, requests, q_rows)
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    sample_begin = torch.cuda.Event(enable_timing=True)
                    wall = time.monotonic_ns()
                    begin.record()
                    state = execute(runner, batch)
                    sample_begin.record()
                    sampled = runner._sample(state.logits, state.spec_decode_metadata)
                    end.record()
                    end.synchronize()
                    elapsed = (time.monotonic_ns() - wall) / 1e6
                    # Copy compact greedy outputs after the device and host timers stop.
                    tokens = sampled.sampled_token_ids.tolist()
                    out = {
                        rid: [t for t in tokens[i] if t >= 0]
                        for i, rid in enumerate(runner.input_batch.req_ids) if rid.startswith("decode-")
                    }
                    timings[name] = {
                        "prefill_rows": p_rows, "requests": requests, "query_rows": q_rows,
                        "target_sample_gpu_ms": begin.elapsed_time(end), "wall_ms": elapsed,
                        "sample_ms": sample_begin.elapsed_time(end),
                        "phases_ms": {key: first.elapsed_time(last) for key, (first, last) in phases.items()},
                        "greedy": out, **shape,
                    }
                result.append(timings)
        return result

    def mixed_gpm(self, arm, repeats):
        import pynvml as nv

        from ..pd_resource_complementary_parallelism.telemetry import get

        uuid, = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        nv.nvmlInit()
        try:
            device = nv.nvmlDeviceGetHandleByUUID(uuid)
            first, last = nv.nvmlGpmSampleAlloc(), nv.nvmlGpmSampleAlloc()
            try:
                cycles = [[arm]] * repeats
                warm = self.mixed_measure(cycles[:4])
                nv.nvmlGpmSampleGet(device, first)
                start = time.monotonic()
                result = self.mixed_measure(cycles)
                finish = time.monotonic()
                nv.nvmlGpmSampleGet(device, last)
                after = self.mixed_measure(cycles[:4])
                return {"duration_ms": (finish - start) * 1000, "nvml_gpm": get(device, first, last),
                        "before": warm, "sampled": result, "after": after}
            finally:
                nv.nvmlGpmSampleFree(first)
                nv.nvmlGpmSampleFree(last)
        finally:
            nv.nvmlShutdown()

    @torch.inference_mode()
    def mixed_margin(self, width, comparison_prefill):
        runner = self.model_runner
        result = {}
        for name, p_rows, queries in (("ar", 0, 1), ("verify", 0, width),
                                       ("mixed_verify", comparison_prefill, width)):
            state = execute(runner, self._mixed_batch(p_rows, 1, queries))
            # Logits are emitted in the native input-batch request order.
            # The prefill request has one logit row and the decoder has q rows.
            prediction = runner.input_batch.req_ids.index("decode-0")
            values, indices = state.logits[prediction].float().topk(2)
            result[name] = {"top2": indices.tolist(), "margin": float(values[0] - values[1])}
        return result
