"""Add readiness checks to the pinned Native scheduler, not a second KV owner."""

from collections import Counter
import inspect
import logging
import os
from textwrap import dedent
from time import monotonic

from vllm.v1.core.sched import scheduler as native
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as NativeAsyncScheduler

from . import runtime

LOG = logging.getLogger(__name__)


def with_readiness_gate():
    # Keep allocation, admission, chunking, output processing and rollback in
    # the pinned upstream scheduler. Fail closed if these three seams change.
    original = dedent(inspect.getsource(native.Scheduler.schedule))
    edits = [
        ("token_budget = self.max_num_scheduled_tokens",
         "token_budget = self.max_num_scheduled_tokens if not self.sd3_backpressure else 0"),
        ("request = self.running[req_index]\n        if input_budget",
         "request = self.running[req_index]\n"
         "        if not self.sd3_allowed(request):\n"
         "            req_index += 1\n"
         "            continue\n"
         "        if input_budget"),
        ("request = request_queue.peek_request()\n            request_id",
         "request = request_queue.peek_request()\n"
         "            if not self.sd3_allowed(request, waiting=True):\n"
         "                skip_request(request_queue)\n"
         "                continue\n"
         "            request_id"),
    ]
    for old, new in edits:
        if original.count(old) != 1:
            raise RuntimeError(f"Unsupported Native scheduler seam: {old!r}")
        original = original.replace(old, new)
    scope = {}
    exec(compile(original, "<sd3-pinned-native-schedule>", "exec"), vars(native), scope)
    return scope["schedule"]


class Readiness:
    _schedule_ready = with_readiness_gate()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sd3_mode = os.environ.get("SD3_POLICY", "dynamic")
        if self.sd3_mode not in {"fixed", "dynamic", "windowed", "verify", "prefill", "balanced"}:
            raise ValueError("Unknown SD3 policy")
        self.sd3_retired = []
        self.sd3_cohorts = {}
        self.sd3_cohort_counts = [0, 0]
        self.sd3_arrival = {}
        self.sd3_turn = 0
        self.sd3_cohort = self.sd3_phase = None
        self.sd3_verify_ids = None
        self.sd3_backpressure = False
        self.sd3_streak = 0
        self.sd3_batches = Counter()
        self.sd3_target_tokens = 0
        self.sd3_target_steps = 0
        self.sd3_verify_steps = 0

    def add_request(self, request):
        if (request.use_structured_output or request.resumable
                or request.sampling_params is None or request.sampling_params.temperature != 0):
            raise ValueError("SD3 currently supports unstructured text Greedy requests only")
        if self.sd3_mode == "fixed":
            cohort = min((0, 1), key=self.sd3_cohort_counts.__getitem__)
            self.sd3_cohorts[request.request_id] = cohort
            self.sd3_cohort_counts[cohort] += 1
        if self.sd3_mode == "balanced":
            # Native request.arrival_time is epoch time. Keep a monotonic
            # receipt in this scheduler rather than subtract unlike clocks.
            self.sd3_arrival[request.request_id] = monotonic()
        super().add_request(request)

    @staticmethod
    def sd3_prefill(request):
        return request.is_prefill_chunk or request.num_computed_tokens < request.num_prompt_tokens

    def schedule(self, throttle_prefills=False):
        runner = runtime.RUNNER
        if runner is None:
            raise RuntimeError("SD3 scheduler must share the UniProc runner")
        # The Native startup kernel warm-up calls sample_tokens directly and
        # consumes its proposals without going through the real scheduler.
        runner.sd3_enabled = True
        mailbox = runner.sd3
        for job in mailbox.ready():
            runner.publish(job)
            for rid in job.live:
                request = self.requests[rid]
                if not request.is_prefill_chunk:
                    request.spec_token_ids = [-1] * job.width

        retained = []
        for event, blocks in self.sd3_retired:
            if event.query():
                self.kv_cache_manager.block_pool.free_blocks(blocks[::-1])
            else:
                retained.append((event, blocks))
        self.sd3_retired = retained

        self.sd3_cohort = self.sd3_phase = None
        self.sd3_verify_ids = None
        self.sd3_backpressure = len(mailbox.jobs) >= mailbox.limit
        ready = [r for r in self.running if r.request_id not in mailbox.pending]
        waiting = bool(self.waiting) and len(self.running) < self.max_num_active_reqs
        if self.sd3_mode == "fixed":
            allowed = {self.sd3_cohorts[r.request_id] for r in ready}
            if waiting:
                allowed.update(self.sd3_cohorts.get(r.request_id) for r in self.waiting)
            self.sd3_cohort = (self.sd3_turn if self.sd3_turn in allowed else
                               1 - self.sd3_turn if 1 - self.sd3_turn in allowed else None)
        elif self.sd3_mode == "windowed":
            verify = [r for r in ready if r.spec_token_ids]
            if not mailbox.jobs and len(verify) >= 4:
                # Open a second cohort only when a greedy all-ready batch
                # would leave no verification work for the next Draft batch.
                # Use the Native queue order. Do not delay small batches.
                self.sd3_verify_ids = {r.request_id for r in verify[:(len(verify)+1)//2]}
        elif self.sd3_mode != "dynamic":
            prefill = [r for r in ready if self.sd3_prefill(r)]
            verify = [r for r in ready if r.spec_token_ids]
            if (prefill or waiting) and verify and self.sd3_streak < 3:
                if self.sd3_mode == "verify":
                    self.sd3_phase = "V"
                elif self.sd3_mode == "prefill":
                    self.sd3_phase = "P"
                else:
                    oldest = min([self.sd3_arrival[r.request_id] for r in prefill]
                                 + ([self.sd3_arrival[self.waiting.peek_request().request_id]]
                                    if waiting else []))
                    self.sd3_phase = "P" if monotonic() - oldest > 0.1 else "V"

        out = self._schedule_ready(throttle_prefills)
        if out.total_num_scheduled_tokens:
            self.sd3_streak = self.sd3_streak + 1 if self.sd3_phase else 0
            if self.sd3_cohort is not None:
                self.sd3_turn = 1 - self.sd3_cohort
            key = (len(out.num_scheduled_tokens), len(out.scheduled_spec_decode_tokens))
            self.sd3_batches[key] += 1
            self.sd3_target_tokens += out.total_num_scheduled_tokens
            self.sd3_target_steps += 1
            self.sd3_verify_steps += bool(out.scheduled_spec_decode_tokens)
            if self.sd3_target_steps in (64, 256) or self.sd3_target_steps % 1024 == 0:
                self._log_sd3_batches()
        elif not self.sd3_backpressure and self.sd3_phase is not None:
            # The preferred work can fail Native KV/token admission. Let the
            # alternate phase proceed on the next step instead of retrying
            # this preference indefinitely under load.
            self.sd3_streak = 3
        elif not self.sd3_backpressure and self.sd3_cohort is not None:
            self.sd3_turn = 1 - self.sd3_cohort
        return out

    def sd3_allowed(self, request, waiting=False):
        rid = request.request_id
        if rid in runtime.RUNNER.sd3.pending:
            return False
        if self.sd3_cohort is not None and self.sd3_cohorts[rid] != self.sd3_cohort:
            return False
        if self.sd3_verify_ids is not None and not waiting and request.spec_token_ids:
            return rid in self.sd3_verify_ids
        if self.sd3_phase == "V":
            return not waiting and bool(request.spec_token_ids)
        if self.sd3_phase == "P":
            return waiting or self.sd3_prefill(request)
        return True

    def _request_blocks_can_be_freed(self, request):
        job = runtime.RUNNER.sd3.pending.get(request.request_id)
        return (job is None or job.event.query()) and super()._request_blocks_can_be_freed(request)

    def _free_request_blocks(self, request):
        job = runtime.RUNNER.sd3.detach(request.request_id)
        if job is not None and not job.event.query():
            blocks = self.kv_cache_manager.pop_blocks_for_free(request)
            if blocks:
                self.sd3_retired.append((job.event, blocks))
        else:
            super()._free_request_blocks(request)

    def _free_request(self, request, *args, **kwargs):
        self.sd3_arrival.pop(request.request_id, None)
        cohort = self.sd3_cohorts.pop(request.request_id, None)
        if cohort is not None:
            self.sd3_cohort_counts[cohort] -= 1
        return super()._free_request(request, *args, **kwargs)

    def has_requests(self):
        runner = runtime.RUNNER
        return (super().has_requests() or bool(self.sd3_retired) or
                bool(runner is not None and runner.sd3.jobs))

    def shutdown(self):
        for event, blocks in self.sd3_retired:
            event.synchronize()
            self.kv_cache_manager.block_pool.free_blocks(blocks[::-1])
        self.sd3_retired.clear()
        self._log_sd3_batches()
        return super().shutdown()

    def _log_sd3_batches(self):
        LOG.warning("SD3 Target steps=%d verify_steps=%d input_tokens=%d "
                    "batch_histogram(all_requests,verify_requests)=%s",
                    self.sd3_target_steps, self.sd3_verify_steps, self.sd3_target_tokens,
                    sorted(self.sd3_batches.items()))


class Scheduler(Readiness, native.Scheduler):
    pass


class AsyncScheduler(Readiness, NativeAsyncScheduler):
    """Use the Native V2 host batch queue in addition to the device pipeline."""
