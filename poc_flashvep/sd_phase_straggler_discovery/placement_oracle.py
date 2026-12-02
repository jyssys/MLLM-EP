"""Replay native round work with real arrivals, finite pages and measured iteration costs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
import json
from math import ceil, log
from pathlib import Path
from random import Random
from statistics import median

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary
from ..pd_sd_composability_discovery.analyze import REQUEST
from .analyze import load, phase_intervals
from .campaign import WIDTH
from .routing import ServiceRouter


class MeasuredCosts:
    def __init__(self, samples):
        records = defaultdict(list)
        for step in samples:
            p, q = step["prefill"], step["decode"]
            if not step["time_ns"]:
                continue
            context = round(step["decode_context_rows"] / max(1, step["active_decode"]) / 4096)
            records[p, q, context].append(step["time_ns"] / 1e9)
        self.bands = defaultdict(list)
        for (p, q, context), timings in records.items():
            self.bands[bool(p), bool(q)].append((p, q, context, median(timings), len(timings)))

    @lru_cache(maxsize=16384)
    def predict(self, p, q, context):
        samples = self.bands[bool(p), bool(q)]
        if not samples:
            raise ValueError("Calibration lacks a native iteration mode")

        def distance(record):
            a, b, c, _, n = record
            delta = abs(log((p + 1) / (a + 1))) + abs(log((q + 1) / (b + 1))) + abs(c - context) / 4
            return delta, -n

        a, b, c, latency, _ = min(samples, key=distance)
        return latency, (a, b, c) == (p, q, context)


@dataclass
class Job:
    index: int
    arrival: float
    prompt: int
    budget: int
    commits: tuple[int, ...]
    queries: tuple[int, ...]
    stratum: str | None = None
    computed: int = 0
    delivered: int = 0
    round: int = 0
    first: float | None = None
    last: float | None = None
    max_gap: float = 0.0
    feedback: float = -1.0

    def reserve(self, chunk, width):
        return ceil((self.computed + self.delivered + chunk + width) / 16)


class ReplayCapacityError(ValueError):
    """A proposed placement exceeds the available resident KV budget."""


@dataclass
class Worker:
    port: int
    jobs: list[Job] = field(default_factory=list)
    retired: list[Job] = field(default_factory=list)
    at: float | None = None
    scheduled: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    def schedule(self, now, costs, width, pages, mixed):
        if self.at is not None or not self.jobs:
            return
        active = [job for job in self.jobs if job.first is not None]
        p_limit = min(mixed, 8192 - (width + 1) * len(active)) if active else 8192
        room = pages - sum(j.reserve(0, width) for j in self.jobs if j.computed)
        remaining_slots = 128 - sum(bool(j.computed) for j in self.jobs)
        if room < 0:
            raise ReplayCapacityError("The replay could not keep resident KV inside the measured page budget")
        self.scheduled = [(job, 0) for job in active]
        for job in self.jobs:
            if job.first is not None or p_limit <= 0 or not job.computed and not remaining_slots:
                continue
            tokens = min(p_limit, job.prompt - job.computed)
            needed = job.reserve(tokens, width) - (job.reserve(0, width) if job.computed else 0)
            if needed <= room:
                room -= needed
                p_limit -= tokens
                self.scheduled.append((job, tokens))
                remaining_slots -= not bool(job.computed)
            elif not job.computed:
                break
        if not self.scheduled:
            raise ReplayCapacityError("The replay requires preemption or more KV than its physical page budget")
        p = sum(chunk for _, chunk in self.scheduled)
        q = sum(job.queries[job.round] for job in active)
        context = round(sum(j.prompt + j.delivered for j in active) / max(1, len(active)) / 4096)
        time, exact = costs.predict(p, q, context)
        self.at = now + time
        self.counts.update(steps=1, exact=exact, prompt=p, pure=p if not active and p >= 4096 else 0)

    def retire(self, feedback=None):
        now = self.at
        for job, chunk in self.scheduled:
            job.computed += chunk
            if job.computed < job.prompt:
                continue
            job.delivered += job.commits[job.round]
            job.round += 1
            if job.first is None:
                job.first = now
            else:
                job.max_gap = max(job.max_gap, now - job.last)
            job.last = now
            if feedback and now - job.feedback >= .05:
                feedback.progress(job.index, job.delivered, now)
                job.feedback = now
            if job.round == len(job.commits):
                self.jobs.remove(job)
                self.retired.append(job)
                if feedback:
                    feedback.finish(job.index, job.delivered, now)
        self.at = None
        self.scheduled.clear()
        return now


def drain_cost(worker, now, costs, width, pages, mixed, new=None):
    forward = deepcopy(worker)
    forward.retired.clear()
    if new is not None:
        forward.jobs.append(deepcopy(new))
    while forward.jobs:
        forward.schedule(now, costs, width, pages, mixed)
        now = forward.retire()
    latency = sum(j.last - j.arrival for j in forward.retired)
    misses = sum(j.first - j.arrival > 5 or j.max_gap > .034 for j in forward.retired)
    return misses, latency


def simulate(jobs, devices, costs, width, config, route, fixed=None):
    workers = [Worker(port) for port in range(devices)]
    pending = iter(sorted(deepcopy(jobs), key=lambda job: job.arrival))
    incoming = next(pending, None)
    router = ServiceRouter(config) if route == "service" else None
    placement = {}
    pages = config["target_capacity_tokens"] // 16
    mixed = config.get("mixed_rows", 128)
    while incoming is not None or any(worker.at is not None for worker in workers):
        earliest = min((w for w in workers if w.at is not None), key=lambda w: w.at, default=None)
        if incoming is not None and (earliest is None or incoming.arrival < earliest.at):
            now = incoming.arrival
            if fixed is not None:
                port = fixed[incoming.index]
            elif router:
                port, _ = router.place(incoming.index, range(devices), incoming.prompt, incoming.budget, now, incoming.stratum)
            elif route == "oracle":
                def cost(worker):
                    before = drain_cost(worker, now, costs, width, pages, mixed)
                    after = drain_cost(worker, now, costs, width, pages, mixed, incoming)
                    return after[0] - before[0], after[1] - before[1], worker.port

                port = min(workers, key=cost).port
            elif route == "round-robin":
                port = incoming.index % devices
            elif route == "least-requests":
                port = min(workers, key=lambda w: (len(w.jobs), w.port)).port
            else:
                port = min(workers, key=lambda w: (sum(j.prompt + j.budget for j in w.jobs), len(w.jobs), w.port)).port
            placement[incoming.index] = port
            workers[port].jobs.append(incoming)
            workers[port].schedule(now, costs, width, pages, mixed)
            incoming = next(pending, None)
        else:
            now = earliest.retire(router)
            earliest.schedule(now, costs, width, pages, mixed)
    retired = [job for worker in workers for job in worker.retired]
    decoder_passed = [job for job in retired if job.max_gap <= .034
                      and (job.last - job.first) / max(1, job.delivered - 1) <= .033]
    joint = sum(job.first - job.arrival <= 5 for job in decoder_passed)
    elapsed = max(job.last for job in retired) - min(job.arrival for job in jobs)
    prompt = sum(w.counts["prompt"] for w in workers)
    return {"n": len(jobs), "completed": len(retired), "evidence": "OFFLINE_ORACLE", "decision": route,
            "ttft_ms": summary((job.first - job.arrival) * 1000 for job in retired),
            "e2e_ms": summary((job.last - job.arrival) * 1000 for job in retired),
            "max_inter_commit_ms": summary(job.max_gap * 1000 for job in retired),
            "engine_decode_successes": len(decoder_passed), "engine_joint_successes": joint,
            "engine_joint_req_s": joint / elapsed, "elapsed_s": elapsed,
            "pure_ge_4096_row_percent": 100 * sum(w.counts["pure"] for w in workers) / prompt,
            "worker_counts": [w.counts for w in workers], "assignments": placement}


def layout_search(jobs, devices, costs, width, config, anchors, attempts):
    """Test joint placement with future-known arrivals and round traces."""
    jobs = sorted(jobs, key=lambda job: job.arrival)
    rng = Random(524579)
    score_per_goal = {
        "goodput": lambda r: (r["engine_decode_successes"] / r["n"] >= .95, r["engine_joint_req_s"],
                              -r["e2e_ms"]["p95"], r["pure_ge_4096_row_percent"]),
        "pure-prefill": lambda r: (r["engine_decode_successes"] / r["n"] >= .95, r["pure_ge_4096_row_percent"],
                                   r["engine_joint_req_s"], -r["e2e_ms"]["p95"]),
    }
    comparisons = {}
    for name, score in score_per_goal.items():
        best = seed = max(anchors, key=score)
        attempts_measured = rejected = 0
        for _ in range(attempts):
            at = rng.randrange(len(jobs) - 1)
            other = rng.randrange(at + 1, min(at + 17, len(jobs)))
            left, right = jobs[at].index, jobs[other].index
            proposal = best["assignments"].copy()
            if proposal[left] == proposal[right]:
                continue
            proposal[left], proposal[right] = proposal[right], proposal[left]
            try:
                tested = simulate(jobs, devices, costs, width, config, f"global-{name}", fixed=proposal)
            except ReplayCapacityError:
                rejected += 1
                continue
            attempts_measured += 1
            if score(tested) > score(best):
                best = tested
        comparisons[name] = {"seed": seed["decision"], "simulated_swaps": attempts_measured,
                             "rejected_infeasible": rejected, "best": best}
    return comparisons


def jobs_from_capture(folder, case):
    client = rows(folder / (case + "_observer") / "requests.jsonl")
    origin = min(r["arrival"] for r in client)
    capture = load(folder / (case + "-observer.json"))
    output = {}
    for rank in capture.values():
        for key, events in rank[0]["geometry"]["tokens"].items():
            if match := REQUEST.match(key):
                output[int(match[1])] = (tuple(event[1] for event in events), tuple(1 + event[2] + event[3] for event in events))
    if len(output) != len(client) or any(row["status"] != "OK" or sum(output[row["study_request_index"]][0]) < len(row["tokens"])
                                        for row in client):
        raise ValueError("Oracle work must come from a complete native retirement ledger")
    flags = load(folder / "controller.json")["argv"]
    source, = [Path(flags[i + 1].split(":", 2)[1]) for i, arg in enumerate(flags) if arg == "--case"
               and flags[i + 1].startswith(case + ":")]
    offered = load(source)["requests"]
    return [Job(r["study_request_index"], r["arrival"] - origin, r["input"], r["expected_output"],
                *output[r["study_request_index"]], offered[r["study_request_index"]].get("yield_stratum")) for r in client]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", type=Path, action="append", required=True, help="Guarded DP1 phase measurement analysis")
    cli.add_argument("--trace", type=Path, required=True, help="Directory containing a held-out native observer")
    cli.add_argument("--case", required=True)
    cli.add_argument("--costs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--devices", type=int, required=True)
    cli.add_argument("--layout-search", type=int, default=0, metavar="SWAPS_PER_OBJECTIVE")
    args = cli.parse_args()
    cfg = load(args.costs)
    native = load(args.trace / "controller.json")
    if cfg["method"] != native["method"]:
        cli.error("Calibrate the same configured decoder")
    fits = [r for source in args.samples for r in load(source)["observations"] if r["evidence"] == "TRACE_ANALYSIS"
            and r["observed"]["gpus"] == 1 and r["method"] == cfg["method"] and r["case"].startswith("fixed")]
    samples = [step for run in fits for worker in run["workers"].values() for step in worker["steps"]]
    jobs = jobs_from_capture(args.trace, args.case)
    costs = MeasuredCosts(samples)
    policies = ("round-robin", "least-requests", "least-tokens", "service", "oracle")
    results = [simulate(jobs, args.devices, costs, WIDTH[cfg["method"]], cfg, route) for route in policies]
    exposed = rows(args.trace / (args.case + "_observer") / "requests.jsonl")
    actual = {"ttft_ms": summary(row["arrival_ttft_ms"] for row in exposed),
              "e2e_ms": summary(1000 * (row["finish"] - row["arrival"]) for row in exposed)}
    reference = {"service-time": "service"}.get(native["replica_routing"], native["replica_routing"])
    anchor = next(r for r in results if r["decision"] == reference)
    errors = {metric: abs(anchor[metric]["p95"] / actual[metric]["p95"] - 1) for metric in actual}
    qualified = max(errors.values()) <= .10
    global_search = layout_search(jobs, args.devices, costs, WIDTH[cfg["method"]], cfg, results, args.layout_search) \
        if qualified and args.layout_search else {}
    args.out.write_text(json.dumps({"calibration": [(r["epoch"], r["case"]) for r in fits],
                                   "trace": str(args.trace), "case": args.case, "results": results,
                                   "anchor": reference, "native_observed": actual, "p95_error": errors,
                                   "timing_qualified": qualified, "global_layout_search": global_search,
                                   "layout_trials_per_objective": args.layout_search}, indent=2) + "\n")


if __name__ == "__main__":
    main()
