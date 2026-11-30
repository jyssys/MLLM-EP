"""Record commit and admission boundaries while retaining the selected native scheduler."""

import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


_events = None
_limit = 50000


def start():
    global _events
    _events = []


def stop():
    global _events
    events, _events = _events, None
    return {"events": events, "truncated": events is not None and len(events) >= _limit}


def active():
    return _events is not None and len(_events) < _limit


class Observation:
    def add_request(self, request):
        if active():
            _events.append({"event": "engine_arrival", "ns": time.monotonic_ns(), "request": request.request_id})
        return super().add_request(request)

    def schedule(self, throttle_prefills=False):
        if not active():
            return super().schedule(throttle_prefills)
        start_ns = time.monotonic_ns()
        waiting = len(self.waiting)
        running = len(self.running)
        output = super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens or waiting:
            _events.append({"event": "schedule", "start_ns": start_ns, "ns": time.monotonic_ns(),
                            "waiting": waiting, "running": running, "query_rows": output.num_scheduled_tokens,
                            "valid_proposals": {key: sum(token >= 0 for token in slots)
                                                for key, slots in output.scheduled_spec_decode_tokens.items()},
                            "reserved_proposals": {key: len(slots)
                                                   for key, slots in output.scheduled_spec_decode_tokens.items()}})
        return output

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        if active() and kv_connector_output.finished_recving:
            _events.append({"event": "kv_receive_seen", "ns": time.monotonic_ns(),
                            "requests": sorted(kv_connector_output.finished_recving)})
        return super()._update_from_kv_xfer_finished(kv_connector_output)

    def _update_waiting_for_remote_kv(self, request):
        traced = active()
        if traced:
            degraded = request.request_id in self.failed_recving_kv_req_ids
        result = super()._update_waiting_for_remote_kv(request)
        if traced:
            _events.append({"event": "kv_ready", "ns": time.monotonic_ns(), "request": request.request_id,
                            "useful_prefix_tokens": request.num_computed_tokens, "recomputed": degraded})
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        output = super().update_from_output(scheduler_output, model_runner_output)
        if active() and output:
            _events.append({"event": "commit", "ns": time.monotonic_ns(),
                            "tokens": {record.request_id: len(record.new_token_ids)
                                       for client in output.values() for record in client.outputs
                                       if record.new_token_ids},
                            "reserved_proposals": {key: len(slots)
                                                   for key, slots in scheduler_output.scheduled_spec_decode_tokens.items()},
                            "valid_proposals": {key: sum(token >= 0 for token in slots)
                                                for key, slots in scheduler_output.scheduled_spec_decode_tokens.items()}})
        return output

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                 num_invalid_spec_tokens, request_id):
        if active() and num_draft_tokens:
            invalid = (num_invalid_spec_tokens or {}).get(request_id, 0)
            _events.append({"event": "spec_round", "ns": time.monotonic_ns(), "request": request_id,
                            "scheduled": num_draft_tokens, "eligible": num_draft_tokens - invalid,
                            "accepted": num_accepted_tokens})
        return super().make_spec_decoding_stats(spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                                num_invalid_spec_tokens, request_id)


class TracedSync(Observation, Scheduler):
    pass


class TracedAsync(Observation, AsyncScheduler):
    pass


class NativeObserver:
    def __new__(cls, vllm_config, *args, **kwargs):
        scheduler = TracedAsync if vllm_config.scheduler_config.async_scheduling else TracedSync
        return scheduler(vllm_config, *args, **kwargs)
