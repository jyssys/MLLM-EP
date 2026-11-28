"""Fence D-local prefill and optionally observe host-ready Decode outputs."""

import hashlib
import inspect
import itertools
import json
import logging
import os
from pathlib import Path
import queue
import re
import textwrap
import threading
import time

from vllm import envs
from vllm.v1.core.sched import scheduler as native_scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import RequestStatus


ASSIST_MARKER = "moe_idle_assist"
SCHEDULER_SHA256 = "2ed2a550b6558b2495eda845a97ae38bcf0225027b9e25fbf00fc3880c1d3941"
# The pinned InputProcessor appends eight lowercase UUID hex digits.
_REQUEST_SUFFIX = re.compile(r"-[0-9a-f]{8}$")
logger = logging.getLogger(__name__)


def _is_assist(request):
    params = request.sampling_params
    extras = params.extra_args if params else None
    return bool(extras and extras.get(ASSIST_MARKER) == 1)


def _is_assist_prefill(request):
    return _is_assist(request) and request.num_computed_tokens < request.num_prompt_tokens


def _has_output_stream(running):
    return any(request.num_output_tokens > 0 or request.num_output_placeholders > 0
               for request in running)


def _replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise RuntimeError(f"Expected one anchor in the pinned vLLM scheduler: {anchor!r}")
    return source.replace(anchor, replacement, 1)


def _build_schedule():
    """Derive the local-prefill and native receive gates from the pinned source."""
    schedule = native_scheduler.Scheduler.schedule
    path = Path(inspect.getsourcefile(schedule))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCHEDULER_SHA256:
        raise RuntimeError("The decode-priority scheduler requires the verified vLLM scheduler source")

    source = textwrap.dedent(inspect.getsource(schedule))
    original_header = "def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n"
    guarded_header = (
        "def _schedule_with_idle_fence(self, throttle_prefills: bool, "
        "idle_decode_fence: bool, idle_receive_fence: bool, receive_deferrals) -> SchedulerOutput:\n"
    )
    source = _replace_once(source, original_header, guarded_header)

    running_anchor = "        if defer_prefills and request.is_prefill_chunk:\n"
    running_gate = (
        "        if idle_decode_fence and _is_assist_prefill(request):\n"
        "            req_index += 1\n"
        "            continue\n\n"
    )
    source = _replace_once(source, running_anchor, running_gate + running_anchor)

    waiting_anchor = "            # try to promote blocked statuses while traversing skipped queue.\n"
    waiting_gate = (
        "            if idle_decode_fence and _is_assist_prefill(request):\n"
        "                request_queue.pop_request()\n"
        "                step_skipped_waiting.prepend_request(request)\n"
        "                continue\n\n"
    )
    source = _replace_once(source, waiting_anchor, waiting_gate + waiting_anchor)

    receive_anchor = "            if load_kv_async:\n                # KVTransfer: loading remote KV, do not allocate for new work.\n"
    receive_gate = (
        "            if (idle_receive_fence and load_kv_async and not _is_assist(request)\n"
        "                    and _has_output_stream(self.running)):\n"
        "                request_queue.pop_request()\n"
        "                step_skipped_waiting.prepend_request(request)\n"
        "                if receive_deferrals is not None:\n"
        "                    receive_deferrals.append(request_id)\n"
        "                continue\n"
    )
    source = _replace_once(source, receive_anchor, receive_gate + receive_anchor)

    namespace = dict(vars(native_scheduler), _is_assist_prefill=_is_assist_prefill,
                     _is_assist=_is_assist, _has_output_stream=_has_output_stream)
    exec(compile(source, f"{path} [decode-priority gates]", "exec"), namespace)
    return namespace["_schedule_with_idle_fence"]


_schedule_with_idle_fence = _build_schedule()


class _TokenClockWriter:
    """Keep formatting and disk writes outside the engine-core thread."""

    def __init__(self, path):
        self.stream = Path(path).open("x", buffering=1)
        self.pending = queue.Queue(maxsize=4096)
        self.dropped_batches = 0
        self.thread = threading.Thread(target=self._write, name="moe-idle-token-clock", daemon=True)
        self.thread.start()

    def submit(self, records):
        try:
            self.pending.put_nowait(records)
        except queue.Full:
            self.dropped_batches += 1

    def _write(self):
        records_written = 0
        tokens_written = 0
        try:
            with self.stream:
                while (records := self.pending.get()) is not None:
                    self.stream.write("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records))
                    records_written += len(records)
                    tokens_written += sum(row["output_count"] for row in records)
                self.stream.write(json.dumps({
                    "record_type": "summary",
                    "records_written": records_written,
                    "tokens_written": tokens_written,
                    "dropped_batches": self.dropped_batches,
                }) + "\n")
        except OSError:
            logger.exception("D token-clock writer stopped before its summary")

    def close(self):
        try:
            self.pending.put(None, timeout=2)
        except queue.Full:
            logger.warning("D token-clock writer could not be drained")
            return
        self.thread.join(timeout=2)


class NativeTokenClockScheduler(AsyncScheduler):
    """Keep native scheduling and optionally tap host-ready model results."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = os.environ.get("MOE_IDLE_TOKEN_CLOCK")
        self._token_clock = _TokenClockWriter(path) if path else None
        self._randomized_request_ids = not envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION

    def update_from_output(self, scheduler_output, model_runner_output):
        token_clock = self._token_clock
        if token_clock is None:
            return super().update_from_output(scheduler_output, model_runner_output)

        # EngineCore calls this after receiving model/sample output. Timestamp
        # the host boundary before bookkeeping, then record only accepted output.
        ready = time.monotonic_ns()
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        processed = time.monotonic_ns()
        records = []
        for client_index, batch in outputs.items():
            for result in batch.outputs:
                if not result.new_token_ids:
                    continue
                request_id = result.request_id
                external_id = _REQUEST_SUFFIX.sub("", request_id) if self._randomized_request_ids else request_id
                records.append({
                    "record_type": "token_ready",
                    "ready_mono_ns": ready,
                    "processed_mono_ns": processed,
                    "request_id": request_id,
                    "external_request_id": external_id,
                    "output_count": len(result.new_token_ids),
                    "client_index": client_index,
                    "finished": result.finished,
                })
        if records:
            token_clock.submit(records)
        return outputs

    def shutdown(self):
        token_clock = self._token_clock
        if token_clock is not None:
            self._token_clock = None
            token_clock.close()
        return super().shutdown()


class DecodePriorityScheduler(NativeTokenClockScheduler):
    """Preserve any pending or active Decode, including a helper's own outputs."""

    allow_blocked_receive_overlap = False
    fence_new_receives = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        trace_path = os.environ.get("MOE_IDLE_SCHEDULER_TRACE")
        self._idle_trace = Path(trace_path).open("x", buffering=1) if trace_path else None

    def _live_requests(self):
        return itertools.chain(self.running, self.waiting, self.skipped_waiting)

    def _must_fence(self, request):
        if _is_assist_prefill(request):
            return False
        if self.allow_blocked_receive_overlap and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # The scheduler sees receive completion only after updating from a model step.
            # A native request ready to promote must fence before walking either queue.
            request_id = request.request_id
            return (
                request_id in self.finished_recving_kv_req_ids
                or request_id in self.failed_recving_kv_req_ids
            )
        return True

    def schedule(self, throttle_prefills=False):
        # AsyncScheduler advances num_computed_tokens when a batch is queued.
        # Protect the helper as soon as that queued batch reaches its first token.
        fence = any(self._must_fence(request) for request in self._live_requests())
        observed = None
        receive_deferrals = None
        if self._idle_trace is not None:
            requests = list(self._live_requests())
            if self.fence_new_receives or any(_is_assist(request) for request in requests):
                receive_deferrals = [] if self.fence_new_receives else None
                observed = {
                    "monotonic_s": time.monotonic(),
                    "decode_fence": fence,
                    "live": {
                        request.request_id: {
                            "assist": _is_assist(request),
                            "status": request.status.name,
                            "prompt": request.num_prompt_tokens,
                            "computed": request.num_computed_tokens,
                            "output_count": request.num_output_tokens,
                            "output_placeholders": request.num_output_placeholders,
                        }
                        for request in requests
                    },
                }
        output = _schedule_with_idle_fence(
            self, throttle_prefills, fence, self.fence_new_receives, receive_deferrals
        )
        if observed is not None:
            observed.update(step=self.current_step, scheduled=output.num_scheduled_tokens)
            if receive_deferrals is not None:
                observed["deferred_receives"] = receive_deferrals
            print(json.dumps(observed, separators=(",", ":")), file=self._idle_trace)
        return output


class ReadyDecodePriorityScheduler(DecodePriorityScheduler):
    """Also use gaps where every native request is still waiting for remote KV."""

    allow_blocked_receive_overlap = True


class ReceiveFencedDecodePriorityScheduler(DecodePriorityScheduler):
    """Defer new native KV receives during an active output stream."""

    # Native scheduler state retains the request and its lease heartbeat while
    # it waits. Already posted copies continue to complete through the connector.
    fence_new_receives = True
