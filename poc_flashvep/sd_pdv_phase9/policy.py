"""Online request state and continuous-batching controls."""

from dataclasses import dataclass
from math import log2


MS = 1_000_000
POLICIES = (
    "native", "prefill", "separate", "load", "deadline", "aggregate", "sass",
    "no_progress", "no_acceptance", "no_adaptive", "no_priority", "global",
    "no_fairness",
)


def ewma(previous, observed, rate=.15):
    return observed if previous is None else previous + (observed - previous) * rate


@dataclass(slots=True)
class RequestState:
    arrival: int
    first: int = 0
    last: int = 0
    selected: int = 0
    committed: int = 0
    rounds: int = 0
    accepted: int = 0
    proposals: int = 0
    progress: float | None = None
    accept_prefix: float | None = None
    positive_gaps: int = 0
    late_gaps: int = 0

    def commit(self, now, progress, proposals, accepted, gap_budget):
        if progress < 1:
            return
        if not self.first:
            self.first = now
        if self.last and now > self.last:
            self.positive_gaps += 1
            self.late_gaps += int(now - self.last > gap_budget * MS)
        self.last = now
        self.committed += progress
        if proposals:
            self.rounds += 1
            self.proposals += proposals
            self.accepted += accepted
            self.progress = ewma(self.progress, progress)
            self.accept_prefix = ewma(self.accept_prefix, accepted / proposals)

    def expected_progress(self, proposals, k, method_prior, use_acceptance=True):
        if not proposals or not k:
            return 1.
        # Training input is an accepted-prefix fraction, not the probability
        # that an arbitrary token is accepted. Observed progress includes bonus
        # tokens and termination, and it can differ from the number of accepts.
        rate = self.accept_prefix if self.accept_prefix is not None else method_prior
        prior = (1. + proposals * rate) if use_acceptance else 1.
        if self.progress is None:
            return prior
        scaled = 1. + (self.progress - 1.) * min(1., proposals / k)
        weight = min(self.rounds / 4, .85) if use_acceptance else 1.
        return min(float(proposals + 1), max(1., prior * (1 - weight) + scaled * weight))

    def slack(self, now, progress, gap, tpot):
        if not self.last:
            return float("inf")
        idle = (now - self.last) / MS
        elapsed = (now - self.first) / MS
        # This is a next-commit control target. It does not predict the
        # request's final percentile or the actual socket delivery time.
        return min(gap - idle, max(0, self.committed - 1 + progress) * tpot - elapsed)


class Cost:
    """Estimate scheduler dispatch-to-result time. Do not label it GPU time."""

    def __init__(self):
        self.decode = {}
        self.prefill_slope = .014
        self.aggregate = None

    @staticmethod
    def bucket(seqs, context):
        return (int(log2(max(1, seqs))), int(log2(max(1, context))) // 2)

    def estimate(self, seqs, context, verify_rows, aware):
        if seqs < 1:
            return 0.
        bucket = self.bucket(seqs, context)
        default = self.aggregate if self.aggregate is not None else 8. + .38 * seqs
        estimate = self.decode.get(bucket, default)
        if aware:
            # Small correction for actual verify rows. Do not assume that
            # low acceptance costs more for a fixed candidate batch.
            estimate += max(0., verify_rows - seqs) * .012
        return max(2., min(100., estimate))

    def observe(self, ms, prefill, seqs, context):
        if not (0 < ms < 1000):
            return
        if prefill:
            base = self.estimate(seqs, context, 0, False)
            marginal = max(.002, min(.10, (ms - base) / prefill))
            self.prefill_slope = ewma(self.prefill_slope, marginal, .10)
        elif seqs:
            bucket = self.bucket(seqs, context)
            self.decode[bucket] = ewma(self.decode.get(bucket), ms)
            self.aggregate = ewma(self.aggregate, ms)


@dataclass(slots=True)
class Choice:
    global_tokens: int
    prefill: int
    predicted_ms: float
    slack_ms: float | None
    reason: str
    priority: bool
    by_request: dict


@dataclass(slots=True)
class Config:
    mode: str = "native"
    prefill: int = 8192
    gap: float = 150.
    tpot: float = 33.
    aging: float = 750.
    gen_aging: float = 180.
    grace: int = 6
    floor: int = 512
    # Fixed development prior. The scheduler updates it with previous
    # observations. It never reads the current request's unobserved outcome.
    prior: float = .20

    def __post_init__(self):
        if self.mode not in POLICIES or self.prefill < 0 or min(self.gap, self.tpot) <= 0:
            raise ValueError("Invalid scheduler policy configuration.")
        if min(self.aging, self.gen_aging, self.grace, self.floor) <= 0:
            raise ValueError("Aging limits and the service floor must be positive.")


def decide(config, cost, now, native_cap, generation, prefill_age_ms, waiting, empty_prefills, k):
    """Choose an independent prompt budget and optional scheduled-token cap.

    Each generation item is (id, state, context, ready verify rows). Prefill
    and generation can coexist. Native KV and allocation checks stay in force.
    """
    mode = config.mode
    cap = min(native_cap, config.prefill)
    count = len(generation)
    context = max((v[2] for v in generation), default=0)
    rows = sum(v[3] for v in generation)
    aware = mode in {"sass", "no_progress", "no_acceptance", "no_adaptive",
                     "no_priority", "no_fairness", "global"}
    base = cost.estimate(count, context, rows, aware)
    deadline = mode not in {"native", "prefill", "separate", "load"}
    rank = {}
    if deadline:
        for rid, state, ctx, work in generation:
            progress = (state.expected_progress(max(0, work - 1), k, config.prior,
                                                mode != "no_acceptance")
                        if aware and mode != "no_progress" else 1.)
            slack = state.slack(now, progress, config.gap, config.tpot)
            # S4 gets the same cumulative and instantaneous deadline, without
            # spec information or the shape-specific cost correction.
            round_ms = (8. + .38 * count if mode == "deadline" else base)
            aged = now - max(state.selected, state.arrival) >= config.gen_aging * MS
            priority = (0 if aged and mode != "no_fairness" else 1,
                        slack - round_ms, state.selected or state.arrival)
            rank[rid] = (priority, slack, progress, round_ms)
    tight = min((v[1] for v in rank.values()), default=None)
    if tight == float("inf"):
        tight = None
    limit, global_tokens, why = cap, native_cap, mode
    if mode == "native":
        limit = native_cap
    elif mode == "no_adaptive":
        limit = cap
    elif mode == "separate" and count:
        limit, why = 0, "generation-only-with-aging"
    elif mode == "load" and count:
        limit = min(cap, 2048 if count >= 12 or waiting >= 8 else 4096)
        global_tokens = min(native_cap, max(2048, limit + rows))
        why = "queue-and-concurrency"
    elif deadline and tight is not None:
        target = min(v[1] - v[3] for v in rank.values())
        # Reserve a small margin for host completion and in-flight work.
        # All deadline policies share both the cap candidates and aging.
        margin = 12.
        if mode == "deadline":
            slope = .014
        else:
            slope = cost.prefill_slope
        raw = max(0, (target - margin) / slope)
        allowed = (0, 256, 512, 1024, 2048, 4096, cap)
        limit = max(x for x in allowed if x <= max(0, min(cap, raw)))
        why = "streaming-slack"
    if prefill_age_ms is not None and mode != "no_fairness":
        if prefill_age_ms >= config.aging or empty_prefills >= config.grace:
            guaranteed = min(cap, config.floor)
            if mode == "separate" and count:
                # Admit a prompt-only turn on the pinned schedule. Do not
                # mix the two types of work to satisfy the fairness guard.
                limit, why = max(guaranteed, 1), "prompt-only-guard"
            elif limit < guaranteed:
                limit, why = guaranteed, "prefill-aging-guard"
    if mode == "global":
        global_tokens = min(native_cap, max(512, rows + limit))
        limit = native_cap
    prediction = base + cost.prefill_slope * limit
    prioritize = bool(rank) and mode != "no_priority"
    return Choice(global_tokens, limit, prediction, tight, why, prioritize, rank)
