"""An online remaining-service baseline with real per-request progress."""

from collections import defaultdict, deque
from dataclasses import dataclass
from time import monotonic_ns


@dataclass
class Work:
    port: int
    prompt: int
    output: int
    stratum: str | None
    emitted: int = 0


class ServiceRouter:
    def __init__(self, costs, natural=False, policy="service-time"):
        self.costs = costs
        self.natural = natural
        self.policy = policy
        self.outstanding = {}
        self.committed = defaultdict(deque)
        self.decode_rate = sorted((int(batch), rate) for batch, rate in costs["decode_tps"].items())
        self.stratum_rates = {name: sorted((int(batch), rate) for batch, rate in rates.items())
                              for name, rates in costs.get("decode_tps_by_stratum", {}).items()}
        self.decode_risk = sorted((int(batch), value) for batch, value in costs.get("decode_miss_rate", {}).items())

    def demand(self, budget):
        if self.natural:
            return min(budget, self.costs["natural_output_estimate"])
        return budget

    def reset(self):
        if self.outstanding:
            raise RuntimeError("A replica routing cohort still has outstanding requests")
        self.committed.clear()

    @staticmethod
    def decode_rate_at(table, active):
        for index, (batch, throughput) in enumerate(table):
            if batch >= active:
                if index and batch > active:
                    low_batch, low_throughput = table[index - 1]
                    return low_throughput + (throughput - low_throughput) * (active - low_batch) / (batch - low_batch)
                return throughput
        return table[-1][1]

    def stratum_weight(self, stratum, active, reference):
        table = self.stratum_rates.get(stratum)
        return reference / self.decode_rate_at(table, active) if table else 1

    def score(self, port, prompt, expected, stratum, stamp):
        assigned = [work for work in self.outstanding.values() if work.port == port]
        prefill = sum(work.prompt for work in assigned if not work.emitted)
        live_decode = sum(bool(work.emitted) for work in assigned)
        active = max(1, live_decode)
        base_rate = self.decode_rate_at(self.decode_rate, active)
        pending_output = sum(max(0, work.output - work.emitted) * self.stratum_weight(work.stratum, active, base_rate)
                             for work in assigned)
        pending_output += expected * self.stratum_weight(stratum, active, base_rate)
        prefill_rate = self.costs["mixed_prefill_tps"] if live_decode else self.costs["pure_prefill_tps"]
        samples = self.committed[port]
        while samples and samples[0][0] < stamp - 2:
            samples.popleft()
        rate = base_rate
        if self.policy != "static-service" and live_decode and len(samples) >= 3 and samples[-1][0] - samples[0][0] >= .3:
            observed = sum(delta * self.stratum_weight(group, active, base_rate)
                           for _, delta, group in samples) / (samples[-1][0] - samples[0][0])
            rate = (rate + min(2 * rate, max(rate / 2, observed))) / 2
        occupancy = sum(work.prompt + work.emitted for work in assigned) + prompt
        capacity = self.costs["target_capacity_tokens"]
        exceeds_capacity = occupancy > capacity
        prompt_seconds = (prefill + prompt) / prefill_rate
        seconds = prompt_seconds + pending_output / rate
        key = (exceeds_capacity, seconds, len(assigned), port)
        if self.policy == "service-slo":
            expected_decode_count = max(1, live_decode + 1)
            predicted_misses = next((value for batch, value in self.decode_risk if batch >= expected_decode_count),
                                    self.decode_risk[-1][1])
            key = (exceeds_capacity, prompt_seconds > 5, predicted_misses >= .05, seconds, len(assigned), port)
        return key, seconds

    def place(self, index, ports, prompt, budget, stamp, stratum=None):
        start = monotonic_ns()
        output = self.demand(budget)
        best, seconds = min(self.score(port, prompt, output, stratum, stamp) for port in ports)
        chosen = best[-1]
        self.outstanding[index] = Work(chosen, prompt, output, stratum)
        return chosen, {"predicted_work_seconds": seconds, "routing_decision_ns": monotonic_ns() - start}

    def progress(self, index, emitted, stamp):
        request = self.outstanding[index]
        if emitted > request.emitted:
            samples = self.committed[request.port]
            stamp = max(stamp, samples[-1][0]) if samples else stamp
            samples.append((stamp, emitted - request.emitted, request.stratum))
            request.emitted = emitted

    def finish(self, index, emitted, stamp):
        self.progress(index, emitted, stamp)
        self.outstanding.pop(index)
