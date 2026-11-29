"""Observe native Decode and receive activity using the pinned asynchronous scheduler."""

import time

from vllm.v1.request import RequestStatus

from ..moe_pd_prefill_heavy_idle_compute_discovery.decode_priority_scheduler import NativeTokenClockScheduler


class DecodeReadyClock(NativeTokenClockScheduler):
    """Record scheduling and KV states without changing the scheduler's decisions."""

    def schedule(self, throttle_prefills=False):
        if self._token_clock is None:
            return super().schedule(throttle_prefills)
        before = time.monotonic_ns()
        waiting = list(self.waiting) + list(self.skipped_waiting)
        receiving = sum(request.status == RequestStatus.WAITING_FOR_REMOTE_KVS for request in waiting)
        received = len(self.finished_recving_kv_req_ids)
        active = len(self.running)
        output = super().schedule(throttle_prefills)
        if not (output.num_scheduled_tokens or receiving or received or waiting or active):
            return output
        cached = output.scheduled_cached_reqs
        sampled = 0
        for request_id, position, tokens in zip(cached.req_ids, cached.num_computed_tokens,
                                                cached.num_output_tokens, strict=True):
            request = self.requests[request_id]
            if position >= request.num_prompt_tokens and (tokens or request.num_output_placeholders):
                sampled += 1
        self._token_clock.submit([{
            "record_type": "schedule", "schedule_mono_ns": before,
            "schedule_return_mono_ns": time.monotonic_ns(),
            "running_before": active, "queued_before": len(waiting),
            "remote_waiting_before": receiving, "remote_ready_before": received,
            "scheduled": len(output.num_scheduled_tokens), "scheduled_decode": sampled,
            "scheduled_rows": output.total_num_scheduled_tokens,
            "output_count": 0,
        }])
        return output
