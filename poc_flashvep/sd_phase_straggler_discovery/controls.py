"""Use a profiled deadline reference and a bounded physical drain intervention."""

import json
import os
from pathlib import Path
from time import monotonic_ns

from ..chunked_prefill_sd_coexecution.controls import AdaptivePrefill


class ControlledPrefill(AdaptivePrefill):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_control = os.environ["PHASE_CONTROL"]
        self.phase_applied_cap = None
        self.phase_commit_ns = {}
        self.phase_zero_at = None
        self.phase_drains = {}
        if self.phase_control == "deadline":
            cost = json.loads(Path(os.environ["PHASE_COST_TABLE"]).read_text())
            self.phase_bands = sorted(cost["bands"], key=lambda band: (band["active"], band["context"]))
            self.phase_allowance_ns = round((cost["engine_deadline_ms"] - cost["server_reserve_ms"]) * 1e6)
            self.phase_starvation_ns = round(cost["max_zero_prefill_ms"] * 1e6)

    def deadline_cap(self, decoders, stamp):
        contexts = max(r.num_computed_tokens for r in decoders)
        table = next((band["frontier"] for band in self.phase_bands
                      if band["active"] >= len(decoders) and band["context"] >= contexts), None)
        if table is None:
            return self.mixed_cap
        age = max(stamp - self.phase_commit_ns.get(req.request_id, stamp) for req in decoders)
        slack = self.phase_allowance_ns - age
        return max((chunk for chunk, latency in table if latency * 1e6 <= slack), default=0)

    def drain_cap(self, decoder, stamp):
        # A single attempt per live decoder. Fixed-output budget is a causal
        # upper bound on remaining work even for requests with natural EOS.
        if decoder.max_tokens - decoder.num_output_tokens > 16:
            return self.mixed_cap
        since, steps = self.phase_drains.get(decoder.request_id, (stamp, 0))
        if stamp - since >= 24_000_000 or steps >= 3:
            return self.mixed_cap
        self.phase_drains[decoder.request_id] = since, steps + 1
        return 0

    def schedule(self, throttle_prefills=False):
        self.phase_applied_cap = None
        decoders = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
        backlog = bool(self.waiting) or len(decoders) < len(self.running)
        runnable = any(r.num_tokens_with_spec + r.num_output_placeholders > r.num_computed_tokens for r in decoders)
        if not backlog or not runnable:
            self.phase_zero_at = None
            return super().schedule(throttle_prefills)
        stamp = monotonic_ns()
        cap = self.mixed_cap
        if self.phase_control == "deadline":
            cap = self.deadline_cap(decoders, stamp)
            if not cap and self.phase_zero_at is None:
                self.phase_zero_at = stamp
            if not cap and stamp - self.phase_zero_at >= self.phase_starvation_ns:
                cap = self.mixed_cap
        elif len(decoders) == 1 and decoders[0].num_output_tokens:
            cap = self.drain_cap(decoders[0], stamp)
        if cap:
            self.phase_zero_at = None
        self.phase_applied_cap = cap
        saved = self.mixed_cap
        self.mixed_cap = cap
        try:
            return super().schedule(throttle_prefills or not cap)
        finally:
            self.mixed_cap = saved

    def update_from_output(self, scheduled, model_output):
        result = super().update_from_output(scheduled, model_output)
        for rid in scheduled.finished_req_ids:
            self.phase_commit_ns.pop(rid, None)
            self.phase_drains.pop(rid, None)
        now = monotonic_ns()
        for client in result.values():
            for request in client.outputs:
                rid = request.request_id
                if request.finish_reason is not None:
                    self.phase_commit_ns.pop(rid, None)
                    self.phase_drains.pop(rid, None)
                elif request.new_token_ids and self.phase_control == "deadline":
                    self.phase_commit_ns[rid] = now
        return result
