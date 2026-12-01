"""Route new requests across simultaneously resident, native Agg and PD pools."""

import asyncio
from copy import copy
from time import monotonic, monotonic_ns

from ..pd_resource_complementary_parallelism import native


def static_router(args, servers):
    producers = [port for role, port, _ in servers if role.startswith("P")]
    decoders = [port for role, port, _ in servers if role.startswith("D")]
    replicas = [port for role, port, _ in servers if role.startswith("R")]
    if tuple(map(len, (producers, decoders, replicas))) != (1, 1, 2):
        raise ValueError("Static hybrid uses one packed PD pair and two aggregated replicas")

    async def dispatch(session, base_args, row, deadline, index, _prefill, _decode, outstanding):
        await asyncio.sleep(max(0, deadline - monotonic()))
        begin = monotonic_ns()
        # Stagger a fixed share of new arrivals without changing either pool's workers.
        fraction = args.hybrid_pd_pct
        is_pd = (index + 1) * fraction // 100 > index * fraction // 100
        assigned = copy(base_args)
        assigned.mode = "pd" if is_pd else "dp"
        elapsed = monotonic_ns() - begin
        result = await native.generate(session, assigned, row, deadline, index,
                                       producers if is_pd else [], decoders if is_pd else replicas, outstanding)
        return result | {"hybrid_route": assigned.mode, "route_decision_ns": elapsed}

    return dispatch
