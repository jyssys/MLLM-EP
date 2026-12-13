"""Route new requests to fixed-K Native DV workers."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from random import Random
import re
from time import monotonic, perf_counter_ns


POLICIES = ("cross", "rr", "random", "queue", "aggregate", "hswa",
            "no_acceptance", "no_progress", "no_tail", "feedback")


def request_class(tokens, cap, natural=False):
    if natural:
        return "natural"
    if tokens >= 12000:
        return "prefill"
    if tokens >= 6000:
        return "balanced"
    if cap >= 768:
        return "generation"
    return "short" if tokens <= 2304 else "context"


def class_of(row):
    return request_class(len(row["prompt"]), row["output_tokens"], row.get("natural", False))


@dataclass
class Worker:
    url: str
    gpu: int
    k: int
    active: int = 0
    work: float = 0.
    waiting: float = 0.
    engine_running: float = 0.
    kv: float = 0.
    sample: float = -1.


class Router:
    def __init__(self, plan, policy, fit, seed, slo_tpot=10., burst=100.):
        self.workers = [Worker(s["url"], s["gpu"], s["phase11_worker_k"])
                        for s in plan if s["role"] == "d"]
        self.np = sum(s["role"] == "p" for s in plan)
        self.policy, self.fit = policy, fit
        self.rng = Random(seed)
        self.slo_tpot, self.burst = slo_tpot, burst
        self.feedback, self.updates = {}, []
        self.seen = defaultdict(int)

    def observe(self, metrics):
        index = {w.gpu:w for w in self.workers}
        for row in metrics:
            w = index.get(row.get("gpu"))
            if w is None or "lines" not in row:
                continue
            values = {}
            for line in row["lines"]:
                m = re.match(r"(?:vllm:)?(num_requests_(?:waiting|running)|kv_cache_usage_perc)(?:\{[^}]*\})? (\S+)",line)
                if m:
                    x = float(m[2])
                    if isfinite(x):
                        values[m[1]] = max(values.get(m[1], 0.), x)
            if values:
                w.waiting = values.get("num_requests_waiting", 0.)
                w.engine_running = values.get("num_requests_running", 0.)
                w.kv = values.get("kv_cache_usage_perc", 0.)
                w.sample = row["time"]

    def estimate(self, row, cls, w, active_policy=None):
        policy = active_policy or self.policy
        model = self.fit.get("by_k", {}).get(str(w.k), {})
        spec = model.get(cls) or model.get("all", {})
        base = model.get("all", {})
        cap = row["output_tokens"]
        out = min(cap, spec.get("output_p50", cap)) if row.get("natural") else cap
        rate = max(1., spec.get("capacity_tok_s", base.get("capacity_tok_s", 500.)))
        service = out / rate
        observed = self.feedback.get((w.gpu, cls), {})
        correct = observed.get("correction", 1.) if policy == "feedback" else 1.
        now = monotonic()
        stale = now-w.sample > 5.
        queue = 0. if stale else .012*w.waiting
        base_score = w.work + service + queue
        score = base_score
        projected = None
        if policy in {"hswa","no_acceptance","no_progress","no_tail","feedback"}:
            # The round interval includes serving time. It is not Draft GPU time.
            by_domain = spec.get("domains", {})
            hist = by_domain.get(row.get("domain"),spec) if policy != "no_acceptance" else spec
            progress = hist.get("progress", 1.)
            round_ms = hist.get("round_ms", hist.get("tpot_p50_ms", 10.))
            tpot = (hist.get("tpot_p50_ms",10.) if policy=="no_progress"
                    else round_ms / max(1., progress))
            tail = (tpot * hist.get("tpot_tail_factor",1.) if policy != "no_tail" else tpot)
            tail *= correct
            gap = (hist.get("gap_p95_ms",60.) * correct if policy != "no_tail" else self.burst)
            projected = tail + 1.0 * w.active
            risk = max(0., projected / self.slo_tpot - 1.)
            risk += .45 * max(0., gap / self.burst - 1.)
            # Soft affinity. Growing reserved work can always override this term.
            score += .11*risk + .14*min(2.,tail/self.slo_tpot)
        return dict(gpu=w.gpu,k=w.k,active=w.active,work_s=w.work,waiting=w.waiting,
                    kv=w.kv,stale=stale,reservation_s=service,predicted_tpot=projected,
                    score=score,aggregate_score=base_score,correction=correct)

    def choose(self, row, ordinal, forced=None):
        start = perf_counter_ns()
        cls = class_of(row)
        workers = self.workers
        if not workers:
            raise ValueError("The router requires at least one DV worker.")
        world = len(workers)
        choices = [self.estimate(row,cls,w) for w in workers]
        eligible = [i for i,c in enumerate(choices) if c["stale"] or c["kv"] < .94]
        under_pressure = not eligible
        if under_pressure:
            # Keep the stream in the experiment. Native admission limits memory.
            eligible = list(range(world))
        pref = ordinal % world
        shadow = None
        if forced is not None:
            idx = forced
        elif self.policy == "cross":
            idx = (ordinal//self.np) % world
        elif self.policy == "rr":
            idx = pref
        elif self.policy == "random":
            idx = self.rng.randrange(world)
        elif self.policy == "queue":
            idx = min(eligible,key=lambda i:(choices[i]["active"] +
                    (0 if choices[i]["stale"] else choices[i]["waiting"]), (i-pref)%world))
        else:
            idx = min(eligible,key=lambda i:(choices[i]["score"],(i-pref)%world))
            shadow = min(eligible,key=lambda i:(choices[i]["aggregate_score"],(i-pref)%world))
        w, value = workers[idx], choices[idx]
        w.active += 1
        w.work += value["reservation_s"]
        return w, dict(policy=self.policy,cls=cls,dv_k=w.k,dv_gpu=w.gpu,ordinal=ordinal,
                       active_before=value["active"],reservation_s=value["reservation_s"],
                       candidates=choices,decision_ns=perf_counter_ns()-start,epoch=monotonic(),
                       all_under_kv_pressure=under_pressure,
                       spillover_from_aggregate=shadow is not None and shadow!=idx,
                       aggregate_gpu=workers[shadow].gpu if shadow is not None else None)

    def release(self, w, selected, result, metrics, spec, current=None):
        w.active -= 1
        w.work = max(0., w.work-selected["reservation_s"])
        if (self.policy!="feedback" or result.get("status")!="OK" or
                not metrics or not metrics.get("tpot_ms")):
            return
        k = (w.gpu, selected["cls"])
        cls = selected["cls"]
        model = self.fit.get("by_k",{}).get(str(w.k),{})
        profile = model.get(cls) or model.get("all",{})
        prior = profile.get("tpot_p50_ms")
        if not prior:
            return
        start = perf_counter_ns()
        previous = self.feedback.setdefault(k,dict(samples=0,ema=1.,correction=1.,last=-1e9,
                                                    accepted=0,drafts=0,rounds=0,committed=0))
        previous["samples"] += 1
        signal = metrics["tpot_ms"]/prior
        if spec:
            previous["accepted"] += int(spec.get("num_accepted_draft_tokens",0))
            previous["drafts"] += int(spec.get("num_draft_tokens",0))
            previous["rounds"] += int(spec.get("num_spec_steps",0))
            previous["committed"] += max(0,len(result["output_ids"])-1)
            if previous["rounds"] and profile.get("progress"):
                observed_progress = previous["committed"] / previous["rounds"]
                if observed_progress > 0:
                    signal = .8*signal + .2*profile["progress"]/observed_progress
        previous["ema"] = .88*previous["ema"]+.12*min(1.6,max(.6,signal))
        now = current if current is not None else monotonic()
        if previous["samples"] < 12 or now-previous["last"] < 5.:
            return
        old = previous["correction"]
        new = min(1.25,max(.8,previous["ema"]))
        if abs(new-old) < .08:
            return
        previous.update(last=now,correction=new)
        self.updates.append(dict(epoch=now,gpu=w.gpu,k=w.k,cls=cls,before=old,after=new,
                                 completed_samples=previous["samples"],accepted=previous["accepted"],
                                 proposals=previous["drafts"],rounds=previous["rounds"],
                                 committed=previous["committed"],decision_ns=perf_counter_ns()-start))
