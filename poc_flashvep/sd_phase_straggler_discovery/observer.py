"""Record the native scheduler's phase gate and unscheduled prompt work."""

import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from ..chunked_prefill_sd_coexecution.controls import AdaptivePrefill
from ..pd_sd_composability_discovery import engine_observer
from ..speculation_aware_elastic_serving import observer as base
from .controls import ControlledPrefill


class PhaseGeometry(base.Geometry):
    def __init__(self):
        super().__init__(temporal=True, sample_queues=True)
        self.pressure = []
        self.pressure_pending = {}
        self.decoder_ids = {}
        self.prefill_ids = {}
        self.cuda_scopes = "PHASE_SCOPE_STRIDE" in os.environ
        self.sequence = 0

    def snapshot(self, scheduler):
        active = []
        running_rows = 0
        running_count = 0
        next_prefill = None
        for request in scheduler.running:
            remaining = request.num_prompt_tokens - request.num_computed_tokens
            if remaining > 0:
                running_rows += remaining
                running_count += 1
                if next_prefill is None:
                    next_prefill = request
            else:
                active.append(request)
        waiting_rows = 0
        waiting_count = 0
        for request in scheduler.waiting:
            remaining = request.num_prompt_tokens - request.num_computed_tokens
            if remaining > 0:
                waiting_rows += remaining
                waiting_count += 1
                if next_prefill is None:
                    next_prefill = request
        blocked_rows = sum(max(0, request.num_prompt_tokens - request.num_computed_tokens)
                           for request in scheduler.skipped_waiting)
        keys = ()
        prefill_key = None
        if 0 < len(active) <= 2 and waiting_rows + running_rows:
            keys = tuple(self.decoder_ids.setdefault(request.request_id, len(self.decoder_ids))
                         for request in active)
            prefill_key = self.prefill_ids.setdefault(next_prefill.request_id, len(self.prefill_ids))
        cap = getattr(scheduler, "mixed_cap", 0) if active and (running_count or waiting_count) else 0
        return (running_count, running_rows, waiting_count, waiting_rows, blocked_rows,
                sum(bool(request.num_output_tokens) for request in active),
                sum(request.num_computed_tokens for request in active), cap, keys,
                prefill_key, scheduler.kv_cache_manager.usage)

    def retire(self, scheduled, result, now):
        state = self.pressure_pending.pop(id(scheduled), None)
        if state is not None:
            _, prefill, total, active, start = self.pending.pop(id(scheduled))
            self.step_events.append((now, start, prefill, total, active))
            self.pressure.append(state)
        for client in result.values():
            for output in client.outputs:
                if output.new_token_ids:
                    rid = output.request_id
                    valid, padding, accepted = self.round_details.pop(rid, (0, 0, 0))
                    reason = -1 if output.finish_reason is None else int(output.finish_reason)
                    self.token_events[rid].append((now, len(output.new_token_ids), valid, padding, accepted,
                                                   reason, output.new_token_ids[-1], output.stop_reason))

    def receipt(self):
        result = super().receipt()
        if len(result["steps"]) != len(self.pressure):
            raise RuntimeError("Phase states and scheduler retirements disagree")
        return result | {
            "pressure_columns": ["running_prefill", "running_prompt_rows", "waiting_prefill",
                                 "waiting_prompt_rows", "blocked_prompt_rows", "decoders_with_output",
                                 "decode_context_rows", "phase_cap", "decoder_keys", "verification_rows",
                                 "sequence", "applied_mixed_cap", "prefill_key", "kv_usage"],
            "pressure": self.pressure, "decoder_ids": list(self.decoder_ids), "prefill_ids": list(self.prefill_ids),
        }


class RecordPhasePressure(base.CountRetirements):
    def schedule(self, throttle_prefills=False):
        recorder = base._active
        if recorder is None:
            return super().schedule(throttle_prefills)
        state = recorder.snapshot(self)
        scheduled = super().schedule(throttle_prefills)
        if scheduled.total_num_scheduled_tokens:
            verification_rows = sum(map(len, scheduled.scheduled_spec_decode_tokens.values()))
            sequence = recorder.sequence
            recorder.sequence += 1
            if recorder.cuda_scopes:
                engine_observer._iterations[id(scheduled)] = sequence
            cap = getattr(self, "phase_applied_cap", None)
            recorder.pressure_pending[id(scheduled)] = (*state[:9], verification_rows, sequence, cap, *state[9:])
        return scheduled

    def update_from_output(self, scheduled, model_output):
        result = super().update_from_output(scheduled, model_output)
        recorder = base._active
        if recorder is not None and recorder.cuda_scopes:
            engine_observer._iterations.pop(id(scheduled), None)
        return result


class PhaseSync(RecordPhasePressure, AdaptivePrefill, Scheduler):
    pass


class PhaseAsync(RecordPhasePressure, AdaptivePrefill, AsyncScheduler):
    pass


class FixedSync(RecordPhasePressure, Scheduler):
    pass


class FixedAsync(RecordPhasePressure, AsyncScheduler):
    pass


class ControlledSync(RecordPhasePressure, ControlledPrefill, Scheduler):
    pass


class ControlledAsync(RecordPhasePressure, ControlledPrefill, AsyncScheduler):
    pass


class PhaseScheduler:
    def __new__(cls, vllm_config, *args, **kwargs):
        phase = "COEXEC_MIXED_CAP" in os.environ
        if "PHASE_CONTROL" in os.environ:
            scheduler = ControlledAsync if vllm_config.scheduler_config.async_scheduling else ControlledSync
        elif vllm_config.scheduler_config.async_scheduling:
            scheduler = PhaseAsync if phase else FixedAsync
        else:
            scheduler = PhaseSync if phase else FixedSync
        return scheduler(vllm_config, *args, **kwargs)


class PhaseWorker(base.CounterWorker):
    def composability_start_phase_pressure(self):
        if base._active is not None:
            raise RuntimeError("A scheduler observer is already running")
        base._active = PhaseGeometry()
        if base._active.cuda_scopes:
            self.composability_start()
        return {"rank": self.rank, "begin_ns": base._active.started_ns}

    def composability_stop_phase_pressure(self):
        scopes = self.composability_stop() if base._active.cuda_scopes else {}
        return scopes | self.composability_stop_geometry()
