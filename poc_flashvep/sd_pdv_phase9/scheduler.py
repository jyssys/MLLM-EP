"""A source-pinned hook for the vLLM V1 scheduler and V2 runner."""

from dataclasses import asdict, replace
from hashlib import sha256
import inspect
from itertools import islice
import json
import os
from pathlib import Path
from textwrap import dedent
from time import monotonic_ns

from vllm.v1.core.sched import scheduler as upstream
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from ..sd_pdv_phase4.shared_draft import GreedyScheduler
from .policy import Config, Cost, MS, RequestState, decide
from .telemetry import batch_key, selected as device_selected


SCHEDULER_SHA = "d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae"
ASYNC_SHA = "38d296e77e4d612e696241c67298eb1ca9b6a48b483cd33d35495bf31691032e"


def _inject_schedule():
    path = Path(upstream.__file__)
    if sha256(path.read_bytes()).hexdigest() != SCHEDULER_SHA:
        raise RuntimeError("The Phase IX hooks require the pinned vLLM scheduler.")
    if sha256(Path(inspect.getfile(AsyncScheduler)).read_bytes()).hexdigest() != ASYNC_SHA:
        raise RuntimeError("The Phase IX hooks require the pinned vLLM async scheduler.")
    s = dedent(inspect.getsource(upstream.Scheduler.schedule))

    def replace(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"Ambiguous Phase IX scheduler hook: {old!r}")
        s = s.replace(old, new, 1)

    replace(
        "    token_budget = self.max_num_scheduled_tokens\n",
        "    token_budget = min(self.max_num_scheduled_tokens, self._p9_choice.global_tokens)\n"
        "    p9_prompt_remaining = self._p9_choice.prefill\n"
        "    p9_verify_remaining = self._p9_verify_cap or self.max_num_scheduled_tokens\n"
        "    p9_prompt_only = self._p9_choice.reason == 'prompt-only-guard'\n"
        "    p9_prompt_rows = {}\n",
    )
    replace(
        "        # Make sure the input position",
        "        p9_prompt = max(0, request.num_prompt_tokens - request.num_computed_tokens)\n"
        "        if p9_prompt:\n"
        "            if p9_prompt_remaining < p9_prompt:\n"
        "                num_new_tokens = min(num_new_tokens, p9_prompt_remaining)\n"
        "        elif p9_prompt_only or (self._p9_verify_cap and num_new_tokens > p9_verify_remaining):\n"
        "            req_index += 1\n"
        "            continue\n"
        "\n"
        "        # Make sure the input position",
    )
    replace(
        "                        input_budget += restored + draft_slots\n",
        "                        input_budget += restored + draft_slots\n"
        "                        p9_removed = p9_prompt_rows.pop(preempted_req_id, 0)\n"
        "                        p9_prompt_remaining += p9_removed\n"
        "                        p9_verify_remaining += restored - p9_removed\n",
    )
    replace(
        "        num_scheduled_tokens[request_id] = num_new_tokens\n"
        "        token_budget -= num_new_tokens\n",
        "        num_scheduled_tokens[request_id] = num_new_tokens\n"
        "        p9_prompt_rows[request_id] = min(p9_prompt, num_new_tokens)\n"
        "        p9_prompt_remaining -= p9_prompt_rows[request_id]\n"
        "        p9_verify_remaining -= num_new_tokens - p9_prompt_rows[request_id]\n"
        "        token_budget -= num_new_tokens\n",
    )
    replace(
        "                num_new_tokens = min(num_new_tokens, request_token_budget)\n"
        "                assert num_new_tokens > 0\n",
        "                p9_prompt = max(0, request.num_prompt_tokens - num_computed_tokens)\n"
        "                if p9_prompt:\n"
        "                    if p9_prompt_remaining == 0:\n"
        "                        skip_request(request_queue)\n"
        "                        continue\n"
        "                    if not pad_spec_decode and p9_prompt_remaining < p9_prompt:\n"
        "                        request_token_budget = min(request_token_budget, p9_prompt_remaining)\n"
        "                elif p9_prompt_only or (self._p9_verify_cap and num_new_tokens > p9_verify_remaining):\n"
        "                    skip_request(request_queue)\n"
        "                    continue\n"
        "                num_new_tokens = min(num_new_tokens, request_token_budget)\n"
        "                assert num_new_tokens > 0\n",
    )
    replace(
        "            num_scheduled_tokens[request_id] = num_new_tokens\n"
        "            token_budget -= num_new_tokens\n",
        "            num_scheduled_tokens[request_id] = num_new_tokens\n"
        "            p9_prompt_rows[request_id] = min(p9_prompt, num_new_tokens)\n"
        "            p9_prompt_remaining -= p9_prompt_rows[request_id]\n"
        "            p9_verify_remaining -= num_new_tokens - p9_prompt_rows[request_id]\n"
        "            token_budget -= num_new_tokens\n",
    )
    replace(
        "    # Check if the scheduling constraints are satisfied.\n",
        "    self._p9_prompt_rows = p9_prompt_rows\n"
        "    assert p9_prompt_remaining >= 0\n"
        "    # Check if the scheduling constraints are satisfied.\n",
    )
    ns = {}
    exec(compile(s, f"{path}::phase9", "exec"), vars(upstream), ns)
    return ns["schedule"]


class PolicyMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.use_v2_model_runner or self.parallel_config.pipeline_parallel_size != 1
                or not self.scheduler_config.enable_chunked_prefill):
            raise ValueError("Phase IX requires V2, PP1 and chunked prefill.")
        if self.is_encoder_decoder or self.need_mamba_block_aligned_split:
            raise ValueError("Phase IX covers dense decoder-only models.")
        self._p9_config = Config(**json.loads(os.environ.get("SD9_POLICY", "{}")))
        self._p9_verify_cap = int(os.environ.get("SD9_VERIFY_CAP", "0"))
        if 0 < self._p9_verify_cap < self.num_spec_tokens + 1:
            raise ValueError("The verify cap must fit a complete speculative round.")
        self._p9_state = {}
        self._p9_pending = {}
        self._p9_cost = Cost()
        self._p9_no_prompt = 0
        self._p9_every = int(os.environ.get("SD9_SAMPLE_EVERY", "0"))
        self._p9_cuda_every = int(os.environ.get("SD9_CUDA_SAMPLE", "0"))
        self._p9_trace = None
        self._p9_events = 0
        self._p9_hook = _inject_schedule() if self._p9_config.mode != "native" or self._p9_verify_cap else None
        if self._p9_every > 0:
            self._p9_trace = Path(os.environ["SD9_TRACE"]).open("x", buffering=131072)
            self._p9_emit(dict(event="metadata", config=asdict(self._p9_config),
                               pid=os.getpid(), gpu=os.environ.get("SD9_GPU"),
                               role=os.environ.get("SD9_ROLE"), k=self.num_spec_tokens,
                               verify_cap=self._p9_verify_cap, scheduler_sha=SCHEDULER_SHA,
                               device_sample=self._p9_cuda_every,
                               time_clock="monotonic_ns", source="engine_scheduler"))
            self._p9_trace.flush()

    def _p9_emit(self, row):
        if self._p9_trace is None:
            return
        self._p9_trace.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self._p9_events += 1
        if self._p9_events % 32 == 0:
            self._p9_trace.flush()

    def add_request(self, request):
        self._p9_state.setdefault(request.request_id, RequestState(monotonic_ns()))
        return super().add_request(request)

    def finish_requests(self, *args, **kwargs):
        finished = super().finish_requests(*args, **kwargs)
        for request in finished:
            self._p9_state.pop(request.request_id, None)
        return finished

    def schedule(self, throttle_prefills=False):
        start = monotonic_ns()
        initial = {r.request_id: r.num_computed_tokens for r in self.running}
        selected = []
        pending_prompt = []
        for req in self.running:
            state = self._p9_state.get(req.request_id)
            if state is None:
                continue
            if req.num_computed_tokens < req.num_prompt_tokens:
                pending_prompt.append(state.arrival)
                continue
            work = req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens
            if (work > 0 and req.next_decode_eligible_step <= self.current_step + 1
                    and not req.num_stale_output_tokens):
                selected.append((req.request_id, state, req.num_computed_tokens, work))
        # A prompt-only guard may not stop decode to serve a prompt that
        # cannot enter the running queue. Running prompt chunks still count.
        separate_blocked = (self._p9_config.mode == "separate" and
            (len(self.running) + self.num_waiting_for_streaming_input >= self.max_num_active_reqs
             or self.kv_cache_manager.usage >= .90))
        if not separate_blocked:
            for queue in (self.waiting, self.kv_holding_waiting):
                for req in islice(queue, 4):
                    state = self._p9_state.get(req.request_id)
                    if state is not None and req.num_computed_tokens < req.num_prompt_tokens:
                        pending_prompt.append(state.arrival)
        age = (start - min(pending_prompt)) / MS if pending_prompt else None
        prior_empty = self._p9_no_prompt
        self._p9_choice = choice = decide(
            self._p9_config, self._p9_cost, start, self.max_num_scheduled_tokens,
            selected, age, len(self.waiting), self._p9_no_prompt, self.num_spec_tokens,
        )
        restored = choice.priority and self.kv_cache_manager.usage < .90
        before = list(self.running) if restored else None
        if restored:
            self.running.sort(key=lambda r: choice.by_request.get(
                r.request_id, ((2, 0, 0), None, None, None))[0])
        begin_native = monotonic_ns()
        if self._p9_hook is None:
            out = super().schedule(throttle_prefills)
            # Each cached request starts at the pre-schedule offset. For a
            # newly admitted request vLLM supplies its pre-forward offset.
            initial.update({r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs})
            prompt = {
                rid: min(q, max(0, self.requests[rid].num_prompt_tokens - initial.get(rid, 0)))
                for rid, q in out.num_scheduled_tokens.items()
            }
        else:
            out = self._p9_hook(self, throttle_prefills)
            prompt = self._p9_prompt_rows
        if before is not None:
            alive = {r.request_id for r in self.running}
            self.running[:] = ([r for r in before if r.request_id in alive]
                               + [r for r in self.running if r.request_id not in initial])
        end = monotonic_ns()
        p_rows = sum(prompt.values())
        self._p9_no_prompt = self._p9_no_prompt + 1 if pending_prompt and not p_rows else 0
        if not out.num_scheduled_tokens:
            return out
        key = batch_key(out) if self._p9_cuda_every else None
        sample = self._p9_every > 0 and (
            device_selected(key, self._p9_cuda_every) if key else self.current_step % self._p9_every == 0)
        d_reqs = sum(q > prompt.get(rid, 0) for rid, q in out.num_scheduled_tokens.items())
        spec_rows = sum(map(len, out.scheduled_spec_decode_tokens.values()))
        context = max((r[2] for r in selected if r[0] in out.num_scheduled_tokens), default=0)
        expected_ms = self._p9_cost.estimate(d_reqs, context, spec_rows + d_reqs,
                                              self._p9_config.mode in {"sass","no_priority","no_adaptive"})
        expected_ms += self._p9_cost.prefill_slope * p_rows
        shadow = (decide(replace(self._p9_config, mode="aggregate"), self._p9_cost,
                        start, self.max_num_scheduled_tokens, selected, age, len(self.waiting),
                        prior_empty, self.num_spec_tokens)
                  if sample and self._p9_config.mode=="sass" else None)
        for rid in out.num_scheduled_tokens:
            state = self._p9_state.get(rid)
            if state is not None:
                state.selected = start
        self._p9_pending[id(out)] = (end, self.current_step, p_rows, d_reqs, context, sample, expected_ms)
        if sample:
            self._p9_emit(dict(event="decision", step=self.current_step, t_ns=start,
                               batch_key=key,
                               schedule_return_ns=end, policy_ns=begin_native-start,
                               scheduler_ns=end-start, ready=len(selected), waiting=len(self.waiting),
                               cap=choice.prefill, global_cap=choice.global_tokens,
                               prompt_rows=p_rows, gen_reqs=d_reqs, verify_rows=spec_rows,
                               generation_query_rows=out.total_num_scheduled_tokens-p_rows,
                               scheduled_proposal_rows=spec_rows,
                               total_rows=out.total_num_scheduled_tokens, reason=choice.reason,
                               context=context, predicted_ms=expected_ms, oldest_prefill_ms=age,
                               shadow_aggregate_prefill_cap=shadow.prefill if shadow else None,
                               shadow_aggregate_slack_ms=shadow.slack_ms if shadow else None,
                               slack_ms=choice.slack_ms, ordered=bool(restored),
                               unscheduled_ready=sum(rid not in out.num_scheduled_tokens for rid, *_ in selected),
                               ready_native_order=[x[0] for x in selected],
                               priority_changed_order=bool(restored and
                                   [rid for rid in out.num_scheduled_tokens if rid in initial] !=
                                   [r.request_id for r in before if r.request_id in out.num_scheduled_tokens]),
                               selected=[
                                   dict(id=rid, rows=q, prefill_rows=prompt.get(rid,0),
                                        proposals=len(out.scheduled_spec_decode_tokens.get(rid,())),
                                        slack=entry[1] if entry and entry[1] != float("inf") else None,
                                        progress=entry[2] if entry else None)
                                   for rid, q in out.num_scheduled_tokens.items()
                                   for entry in (choice.by_request.get(rid),)]))
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        completion = monotonic_ns()
        pending = self._p9_pending.pop(id(scheduler_output), None)
        sampled = model_runner_output.sampled_token_ids
        invalid = scheduler_output.num_invalid_spec_tokens or {}
        # Snapshot proposals and the raw accepted count before an EOS cut
        # can truncate the token list in the base scheduler.
        counts = {}
        if sampled:
            for rid, ids in scheduler_output.scheduled_spec_decode_tokens.items():
                idx = model_runner_output.req_id_to_index.get(rid)
                if idx is not None:
                    n = max(0, len(ids) - invalid.get(rid, 0))
                    counts[rid] = (n, min(n, max(0, len(sampled[idx])-self.num_sampled_tokens_per_step)))
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        now = monotonic_ns()
        commits = []
        for stream in outputs.values():
            for event in stream.outputs:
                rid = event.request_id
                state = self._p9_state.get(rid)
                if state is None:
                    continue
                n = len(event.new_token_ids)
                if n:
                    proposed, accepted = counts.get(rid, (0, 0))
                    previous = state.last
                    state.commit(now, n, proposed, accepted, self._p9_config.gap)
                    if pending and pending[5]:
                        commits.append(dict(id=rid, tokens=n, proposals=proposed, accepted=accepted,
                                            prior_ns=previous, first_ns=state.first,
                                            position=state.committed, rounds=state.rounds,
                                            late=state.late_gaps, gaps=state.positive_gaps))
                if event.finish_reason is not None and rid not in self.requests:
                    self._p9_state.pop(rid, None)
        if pending:
            t, step, prompt, seqs, context, sample, pred = pending
            elapsed = (completion - t) / MS
            self._p9_cost.observe(elapsed, prompt, seqs, context)
            if sample:
                self._p9_emit(dict(event="result", step=step, t_ns=now,
                                   host_service_ms=elapsed, observation_to_commit_ms=(now-completion)/MS,
                                   predicted_ms=pred, commits=commits))
        return outputs


class StreamingAsyncScheduler(PolicyMixin, AsyncScheduler):
    pass


class StreamingSyncScheduler(PolicyMixin, upstream.Scheduler):
    pass


class StreamingSharedScheduler(PolicyMixin, GreedyScheduler):
    pass


def native(*args, **kwargs):
    """Preserve the installed runtime's final async-mode decision."""
    config = kwargs.get("vllm_config") or args[0]
    cls = StreamingAsyncScheduler if config.scheduler_config.async_scheduling else StreamingSyncScheduler
    return cls(*args, **kwargs)
