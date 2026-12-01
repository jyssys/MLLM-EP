"""Account for native scheduler retirements with no CUDA callbacks or synchronization."""

from collections import Counter, defaultdict
import os
from time import monotonic_ns

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from ..chunked_prefill_sd_coexecution.controls import AdaptivePrefill
from ..pd_sd_composability_discovery.worker import ComposabilityWorker


class Geometry:
    def __init__(self, temporal=False):
        self.started_ns = monotonic_ns()
        self.pending = {}
        self.phases = defaultdict(Counter)
        self.active_decoders = Counter()
        self.requests = defaultdict(Counter)
        self.verified = set()
        self.last_commit = {}
        self.gaps_ns = []
        self.current_spell = None
        self.prefill_spells = []
        self.temporal = temporal
        if temporal:
            self.step_events = []
            self.token_events = defaultdict(list)
            self.round_details = {}

    def retire(self, scheduled, result, now):
        step = self.pending.pop(id(scheduled), None)
        if step is not None:
            phase, prefill, total, active, start = step
            stats = self.phases[phase]
            stats["steps"] += 1
            stats["prefill_rows"] += prefill
            stats["query_rows"] += total
            stats["schedule_to_retire_ns"] += now - start
            self.active_decoders[active] += 1
            if self.temporal:
                self.step_events.append((now, start, prefill, total, active))
            if phase == "pure":
                if self.current_spell is None:
                    self.current_spell = [start, now, 0, 0]
                spell = self.current_spell
                spell[1] = now
                spell[2] += 1
                spell[3] += prefill
                if prefill > 128:
                    stats["large_steps"] += 1
                    stats["large_rows"] += prefill
            else:
                self.close_spell()
        for client in result.values():
            for output in client.outputs:
                count = len(output.new_token_ids)
                if not count:
                    continue
                rid = output.request_id
                request = self.requests[rid]
                request["tokens"] += count
                request["commits"] += 1
                if rid in self.verified:
                    request["verify_commits"] += 1
                    request["verify_tokens"] += count
                if rid in self.last_commit:
                    self.gaps_ns.append(now - self.last_commit[rid])
                self.last_commit[rid] = now
                if self.temporal:
                    valid, pad, accepted = self.round_details.pop(rid, (0, 0, 0))
                    reason = -1 if output.finish_reason is None else int(output.finish_reason)
                    stop = output.stop_reason
                    self.token_events[rid].append((now, count, valid, pad, accepted, reason,
                                                    output.new_token_ids[-1], stop))

    def close_spell(self):
        if self.current_spell is not None:
            self.prefill_spells.append(self.current_spell)
            self.current_spell = None

    def receipt(self):
        self.close_spell()
        result = {"begin_ns": self.started_ns, "end_ns": monotonic_ns(), "pending": len(self.pending),
                  "phases": dict(self.phases), "active_decoders": self.active_decoders,
                  "spells_columns": ["first_scheduled_ns", "last_retired_ns", "steps", "prefill_rows"],
                  "pure_prefill_spells": self.prefill_spells, "requests": dict(self.requests),
                  "inter_commit_gap_ns": self.gaps_ns}
        if self.temporal:
            result.update(steps=self.step_events, tokens=dict(self.token_events),
                          step_columns=["retired_ns", "scheduled_ns", "prompt_rows", "all_rows", "active_decoders"],
                          token_columns=["commit_ns", "emitted", "valid_proposals", "padding", "accepted",
                                         "finish_reason", "last_token_id", "stop_reason"])
        return result


_active = None


class CountRetirements:
    def schedule(self, throttle_prefills=False):
        if _active is None:
            return super().schedule(throttle_prefills)
        start = monotonic_ns()
        active = sum(req.num_computed_tokens >= req.num_prompt_tokens for req in self.running)
        scheduled = super().schedule(throttle_prefills)
        total = scheduled.total_num_scheduled_tokens
        if total:
            # Scheduler._update_after_schedule has advanced the computed cursor
            # by the just-scheduled rows. Count only original prompt positions.
            prefill = sum(min(rows, max(0, req.num_prompt_tokens - req.num_computed_tokens + rows))
                          for rid, rows in scheduled.num_scheduled_tokens.items()
                          if (req := self.requests.get(rid)) is not None)
            phase = "pure" if prefill == total else "mixed" if prefill else "decode"
            _active.pending[id(scheduled)] = (phase, prefill, total, active, start)
        return scheduled

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                 num_invalid_spec_tokens, request_id):
        if _active is not None and num_draft_tokens:
            row = _active.requests[request_id]
            valid = num_draft_tokens - (num_invalid_spec_tokens or {}).get(request_id, 0)
            if _active.temporal:
                _active.round_details[request_id] = (valid, num_draft_tokens - valid, num_accepted_tokens)
            if valid:
                _active.verified.add(request_id)
                row["verify_rounds"] += 1
                row["proposals"] += valid
                row["accepted"] += num_accepted_tokens
        return super().make_spec_decoding_stats(spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                                num_invalid_spec_tokens, request_id)

    def update_from_output(self, scheduler_output, model_runner_output):
        if _active is not None:
            _active.verified.clear()
            if _active.temporal:
                _active.round_details.clear()
        result = super().update_from_output(scheduler_output, model_runner_output)
        if _active is not None:
            _active.retire(scheduler_output, result, monotonic_ns())
        return result


class ChunkedSync(CountRetirements, AdaptivePrefill, Scheduler):
    pass


class ChunkedAsync(CountRetirements, AdaptivePrefill, AsyncScheduler):
    pass


class PlainSync(CountRetirements, Scheduler):
    pass


class PlainAsync(CountRetirements, AsyncScheduler):
    pass


class CounterScheduler:
    def __new__(cls, vllm_config, *args, **kwargs):
        mixed = os.environ.get("COEXEC_MIXED_CAP") is not None
        if vllm_config.scheduler_config.async_scheduling:
            scheduler = ChunkedAsync if mixed else PlainAsync
        else:
            scheduler = ChunkedSync if mixed else PlainSync
        return scheduler(vllm_config, *args, **kwargs)


class CounterWorker(ComposabilityWorker):
    def composability_start_geometry(self, temporal=False):
        global _active
        if _active is not None:
            raise RuntimeError("Counters already recording")
        _active = Geometry(temporal)
        return {"rank": self.rank, "begin_ns": _active.started_ns}

    def composability_stop_geometry(self):
        global _active
        if _active is None:
            raise RuntimeError("Counters were not started")
        receipt = _active.receipt()
        _active = None
        return {"rank": self.rank, "geometry": receipt}

    def composability_start_temporal(self):
        self.composability_start_geometry(temporal=True)
        return self.composability_start()

    def composability_stop_temporal(self):
        scope = self.composability_stop()
        return scope | self.composability_stop_geometry()
