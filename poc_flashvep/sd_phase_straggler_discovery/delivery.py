"""Clock the native output path on the same host without GPU synchronization."""

import asyncio
from bisect import bisect_left
from collections import defaultdict
from functools import wraps
import gc
import json
import os
from time import monotonic_ns, thread_time_ns


START_PATH = "/phase-delivery/start"
STOP_PATH = "/phase-delivery/stop"


class BodyClock:
    """Associate bytes accepted by aiohttp's parser with yielded SSE lines."""

    def __init__(self):
        self.watching = 0
        self.feeds = {}

    def install(self):
        from aiohttp import StreamReader

        native_feed = StreamReader.feed_data

        @wraps(native_feed)
        def feed(stream, data, *args, **kwargs):
            if self.watching and data:
                ends, stamps = self.feeds.setdefault(id(stream), ([], []))
                ends.append(stream.total_bytes + len(data))
                stamps.append(monotonic_ns())
            return native_feed(stream, data, *args, **kwargs)

        StreamReader.feed_data = feed

    def arrival(self, stream, offset):
        ends, stamps = self.feeds.get(id(stream), ([], []))
        index = bisect_left(ends, offset)
        return stamps[index] if index < len(stamps) else None

    def finish(self, stream):
        self.watching -= 1
        if stream is not None:
            self.feeds.pop(id(stream), None)
        if not self.watching:
            self.feeds.clear()


def counts(request_output):
    tokens = [choice.token_ids for choice in request_output.outputs if hasattr(choice, "token_ids")]
    return sum(map(len, tokens)), next((ids[-1] for ids in reversed(tokens) if ids), None)


class DeliveryClock:
    def __init__(self):
        self.ledger = None
        self.gc_started = {}
        self.gc_intervals = []
        self.measure_loop = "PHASE_DELIVERY_LOOP_CLOCK" in os.environ
        self.loop_ticks = defaultdict(list)

    def gc_clock(self, phase, info):
        generation = info["generation"]
        now = monotonic_ns()
        if phase == "start":
            self.gc_started[generation] = now
        elif (started := self.gc_started.pop(generation, None)) is not None:
            self.gc_intervals.append((started, now, generation, info["collected"]))

    def record(self, request_id, stage, tokens, last_token, *clock):
        if self.ledger is not None and tokens:
            self.ledger[stage][request_id].append((tokens, last_token, *clock))

    def loop_tick(self, request_id, put_ns, put_cpu_ns):
        if self.ledger is not None:
            self.loop_ticks[request_id].append((put_ns, monotonic_ns(), thread_time_ns() - put_cpu_ns))

    def install(self):
        from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

        native_process = OutputProcessor.process_outputs
        native_put = RequestOutputCollector.put
        native_get = RequestOutputCollector.get
        native_get_nowait = RequestOutputCollector.get_nowait

        @wraps(native_process)
        def process(processor, engine_outputs, engine_core_timestamp=None, *args, **kwargs):
            if self.ledger is not None:
                now = monotonic_ns()
                for row in engine_outputs:
                    if row.new_token_ids:
                        self.record(row.request_id, "processor_enter", len(row.new_token_ids), row.new_token_ids[-1],
                                    now, round(engine_core_timestamp * 1e9) if engine_core_timestamp else None)
            return native_process(processor, engine_outputs, engine_core_timestamp, *args, **kwargs)

        @wraps(native_put)
        def put(collector, output):
            probe = None
            if self.ledger is not None and hasattr(output, "outputs"):
                now = monotonic_ns()
                size, terminal = counts(output)
                self.record(output.request_id, "collector_put", size, terminal, now, collector.output is not None)
                if self.measure_loop and size:
                    probe = (output.request_id, now, thread_time_ns())
            result = native_put(collector, output)
            if probe is not None:
                asyncio.get_running_loop().call_soon(self.loop_tick, *probe)
            return result

        def take(output):
            if self.ledger is not None and hasattr(output, "outputs"):
                self.record(output.request_id, "collector_get", *counts(output), monotonic_ns())
            return output

        @wraps(native_get)
        async def get(collector):
            return take(await native_get(collector))

        @wraps(native_get_nowait)
        def get_nowait(collector):
            return take(native_get_nowait(collector))

        OutputProcessor.process_outputs = process
        RequestOutputCollector.put = put
        RequestOutputCollector.get = get
        RequestOutputCollector.get_nowait = get_nowait


class Middleware:
    """Add opt-in output clocks to the loopback experiment server only."""

    def __init__(self, app):
        self.app = app
        self.clock = DeliveryClock()
        self.clock.install()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path in {START_PATH, STOP_PATH} and scope.get("method") == "POST":
            from starlette.responses import JSONResponse

            try:
                if scope.get("client", (None,))[0] != "127.0.0.1":
                    raise ValueError("Delivery measurements are loopback only")
                if path == START_PATH:
                    if self.clock.ledger is not None:
                        raise ValueError("Delivery observer already running")
                    self.clock.ledger = defaultdict(lambda: defaultdict(list))
                    self.clock.gc_started.clear()
                    self.clock.gc_intervals.clear()
                    self.clock.loop_ticks.clear()
                    gc.callbacks.append(self.clock.gc_clock)
                    receipt = {"start_ns": monotonic_ns()}
                else:
                    if self.clock.ledger is None:
                        raise ValueError("Delivery observer was not started")
                    gc.callbacks.remove(self.clock.gc_clock)
                    receipt = {"end_ns": monotonic_ns(), "events": self.clock.ledger,
                               "gc_intervals_ns": self.clock.gc_intervals.copy()}
                    if self.clock.measure_loop:
                        receipt["loop_ticks_ns"] = dict(self.clock.loop_ticks)
                    self.clock.ledger = None
                response = JSONResponse(receipt)
            except ValueError as error:
                response = JSONResponse({"error": str(error)}, 409)
            return await response(scope, receive, send)
        if path != "/v1/completions" or self.clock.ledger is None:
            return await self.app(scope, receive, send)

        async def transmit(message):
            body = message.get("body", b"")
            record = None
            if message["type"] == "http.response.body" and body.startswith(b"data: {"):
                before = monotonic_ns()
                event = json.loads(body[6:])
                token_ids = event.get("choices", [{}])[0].get("token_ids") if event.get("choices") else None
                if token_ids:
                    record = (event["id"], len(token_ids), token_ids[-1], before)
            await send(message)
            if record is not None:
                request_id, tokens, last_token, before = record
                self.clock.record(request_id, "sse", tokens, last_token, before, monotonic_ns())

        return await self.app(scope, receive, transmit)
