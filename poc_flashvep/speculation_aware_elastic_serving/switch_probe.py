"""Measure drained architecture changes using fresh or resident native workers."""

import asyncio
from contextlib import AsyncExitStack
from copy import copy
from subprocess import TimeoutExpired
from time import monotonic

import aiohttp

from ..pd_resource_complementary_parallelism import native
from ..pd_resource_complementary_parallelism.decode_stream import IsolatedDecodeClient
from ..pd_sd_composability_discovery.serving import rpc


def close_servers(servers):
    for _, _, server in servers:
        if server.poll() is None:
            server.terminate()
    for _, _, server in servers:
        try:
            server.wait(timeout=20)
        except TimeoutExpired:
            server.kill()
            server.wait(timeout=10)


async def boot(base, mode, number, session, reader):
    args = copy(base)
    args.mode = mode
    args.out = base.out / f"boot-{number}-{mode}"
    args.out.mkdir()
    connectors = mode == "pd" or base.resident_transition
    args.cross_layer_blocks = connectors
    if base.resident_transition:
        args.additional_server_flags = [*args.additional_server_flags, *args.aggregate_server_flags]
    args.decode_client = reader
    servers = []
    started = monotonic()
    try:
        for index, role in enumerate(("P", "D") if connectors else ("R", "R")):
            member = 0 if connectors else index
            servers.append(native.launch(args, role, member, index, 1, args.port + index))
        launched = monotonic()
        await asyncio.gather(*(native.ready(session, worker) for worker in servers))
        healthy = monotonic()
        layouts = await rpc(session, servers, "composability_layout")
        if {records[0]["cache_num_blocks"] for records in layouts.values()} != {args.target_blocks}:
            raise RuntimeError("Restart changed the pinned target page count")
        if connectors and not all(records[0]["packed_allocated"] for records in layouts.values()):
            raise RuntimeError("The PD restart needs the same packed connector contract")
        receipt = {"spawn_begin": started, "spawn_return": launched, "health_ready": healthy,
                   "layout_ready": monotonic(), "placements": layouts,
                   "pids": {role: process.pid for role, _, process in servers}}
        native.write(args.out / "startup.json", receipt)
        return args, servers, receipt
    except BaseException:
        close_servers(servers)
        raise


def request(session, args, servers, row, deadline, index, concurrent):
    d = [port for _, port, _ in servers]
    p = []
    if args.mode == "pd":
        p = [port for label, port, _ in servers if label.startswith("P")]
        d = [port for label, port, _ in servers if label.startswith("D")]
    return native.generate(session, args, row, deadline, index, p, d, concurrent)


async def transfer_counter(session, servers):
    for role, port, _ in servers:
        if not role.startswith("D"):
            continue
        async with session.get(native.URL(port, "metrics"), timeout=10) as response:
            response.raise_for_status()
            return int(sum(float(item[3]) for line in (await response.text()).splitlines()
                           if (item := native.METRIC.match(line)) and item[1] == "vllm:nixl_bytes_transferred_sum"))
    return 0


async def measure(base, case):
    _, _, prompts, _ = case
    durations = []
    servers = []
    async with AsyncExitStack() as stack:
        session = await stack.enter_async_context(aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=330), connector=aiohttp.TCPConnector(limit=0), trust_env=False))
        reader = await stack.enter_async_context(IsolatedDecodeClient(base.reader_cpus))
        try:
            args, servers, resident = await boot(base, base.mode, 0, session, reader)
            initial_counts = {port: 0 for _, port, _ in servers}
            initial = await request(session, args, servers, prompts[0], monotonic(), 1000, initial_counts)
            if initial["status"] != "OK":
                raise RuntimeError("Initial native generation failed")
            native.write(base.out / "switch-initial.json", initial)
            last_transport = 0
            if base.resident_transition:
                warm_pd = copy(args)
                warm_pd.mode = "pd"
                warm = await request(session, warm_pd, servers, prompts[0], monotonic(), 1001, initial_counts)
                if warm["status"] != "OK" or not any(warm.get("remote_block_groups", ())):
                    raise RuntimeError("A resident role requires a real, warmed packed handoff")
                last_transport = await transfer_counter(session, servers)
                warm["received_kv_bytes"] = last_transport
                native.write(base.out / "warm-native-handoff.json", warm)
            for step in range(1, base.transition_count + 1):
                old_mode = args.mode
                new_mode = "dp" if old_mode == "pd" else "pd"
                counts = {port: 0 for _, port, _ in servers}
                submit = monotonic()
                inflight = [asyncio.create_task(request(session, args, servers, r, submit, step * 100 + i, counts))
                            for i, r in enumerate(prompts[1:3])]
                await asyncio.sleep(.35)
                begin = monotonic()
                at_drain = counts.copy()
                drained = await asyncio.gather(*inflight)
                drain_finished = monotonic()
                if any(row["status"] != "OK" for row in drained):
                    raise RuntimeError("A request was lost during drain")
                if base.resident_transition:
                    route_begin = monotonic()
                    args.mode = new_mode
                    route_ready = monotonic()
                    engines_stopped = route_begin
                    startup = {"spawn_begin": route_ready, "spawn_return": route_ready,
                               "health_ready": route_ready, "layout_ready": route_ready,
                               "placements": resident["placements"], "pids": resident["pids"]}
                else:
                    close_servers(servers)
                    servers = []
                    engines_stopped = monotonic()
                    args, servers, startup = await boot(base, new_mode, step, session, reader)
                # This client request arrived when admission closed. Its first
                # execution also includes the new engine's one-time handoff work.
                queued = await request(session, args, servers, prompts[0], begin, step * 100 + 2,
                                       {port: 0 for _, port, _ in servers})
                if queued["status"] != "OK":
                    raise RuntimeError("The first waiting request failed after restart")
                if (new_mode == "pd") != any(queued.get("remote_block_groups", ())):
                    raise RuntimeError("The first waiting request did not execute its selected path")
                transferred = await transfer_counter(session, servers)
                # A resident snapshot covers the drained and newly admitted requests.
                baseline = last_transport if base.resident_transition else 0
                durations.append({"old_mode": old_mode, "new_mode": new_mode, "switch_index": step,
                                  "close_admission": begin, "outstanding_at_drain": at_drain,
                                  "drain_finished": drain_finished, "old_engines_stopped": engines_stopped,
                                  "new_startup": startup, "admission_delay_s": queued["start"] - begin,
                                  "resident": base.resident_transition,
                                  "queued_request": queued, "drained_requests": drained,
                                  "same_first_sequence": queued["tokens"] == initial["tokens"],
                                  "received_kv_bytes_since_last_snapshot": transferred - baseline,
                                  "migrated_live_kv_bytes": 0, "evidence": "MEASURED_PHYSICAL"})
                last_transport = transferred
                native.write(base.out / "switch-timings.json", durations)
        finally:
            close_servers(servers)
