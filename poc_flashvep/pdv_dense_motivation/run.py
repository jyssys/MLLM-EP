"""Native live Search with a fixed semantic verification interval and strict receipts."""

import asyncio
from contextvars import ContextVar
from math import isfinite
from time import monotonic

from ..pdv_feedback_aware_placement import run as prior
from ..pdv_feedback_aware_placement.verifiers import llemma_steps


_dense_llama = ContextVar("dense_llama_semantic_step", default=False)


def parser():
    p = prior_parser()
    p.add_argument("--verify-every", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--warm-wave", type=int, default=8)
    p.add_argument("--warm-gap", type=float, default=0.035)
    return p


prior_parser = prior.parser


def verification_complete(out):
    """Check that the returned answer and each planned check have actual scores."""
    selected = next((x.get("selected") for x in reversed(out["dag"]) if x["id"] == "answer"), None)
    checks = out["verifications"]
    if not selected or not checks or out["status"] != "OK":
        return False
    if not any(selected in x["branches"] for x in checks):
        return False
    for x in checks:
        scores = x.get("scores", ())
        if ("ended" not in x or not x["branches"] or len(scores) != len(x["branches"])
                or not all(isfinite(score) for score in scores)):
            return False
        if x["v_type"] == "think":
            counts = x.get("v_decision_counts", ())
            if len(counts) != len(scores) or not all(counts) or min(scores) < 0:
                return False
    return True


class DenseSearch(prior.Search):
    async def emit(self, lane, body, base, at, ident, trace, first=None, finished=None):
        dense = _dense_llama.get() and body.get("stop") == [" ки"]
        if dense:
            body = dict(body, stop=["\n\n"])
            trace["native_step_boundary"] = "\n\n"
        outputs = await super().emit(lane, body, base, at, ident, trace, first, finished)
        if dense:
            for b in outputs:
                b["native_stop_reason"] = b["stop_reason"]
                if b["stop_reason"] == "\n\n":
                    b["stop_reason"] = " ки"
        return outputs

    async def generation(self, row, node, **kw):
        token = _dense_llama.set(self.a.verifier == "llama" and bool(kw.get("step")))
        try:
            children = await super().generation(row, node, **kw)
        finally:
            dense = _dense_llama.get()
            _dense_llama.reset(token)
        if dense:
            for branch in kw["out"]["branches"]:
                if branch["group"] == kw["name"] and "native_stop_reason" in branch:
                    branch["stop_reason"] = branch["native_stop_reason"]
        return children

    async def search(self, row, out, ordinal):
        if self.a.algorithm != "beam" or self.a.terminal_every:
            return await super().search(row, out, ordinal)
        out["search_algorithm"] = "semantic_beam"
        out["verification_interval"] = self.a.verify_every
        live = [(dict(id="root", ids=[], text="", group="arrival", finished=False), 0.)]
        leaves = []
        gate = "arrival"
        splitter = llemma_steps if self.a.verifier == "llama" else prior.make_steps
        seed = row["seed"]
        interval = self.a.verify_every

        async def extend(nodes, r, step, fanout, parent=None):
            groups = await asyncio.gather(*(
                self.generation(row, node, n=fanout, seed=seed + 40000*r + 1000*step + i,
                                out=out, name=f"g{r}.{step}.{i}", round_id=r, step=True,
                                parents=[parent, node["group"]] if parent else [node["group"]],
                                ordinal=ordinal+i)
                for i, node in enumerate(nodes)
            ))
            fresh = [node for group in groups for node in group]
            if not self.a.semantic_steps:
                return fresh
            # Formatting boundaries do not count as complete reasoning steps.
            # One bounded continuation per boundary is the declared repair budget.
            retry = [node for node in fresh if node["boundary"] and not node["finished"]
                     and not node["recent_content"]]
            out["formatting_continuations"] += len(retry)
            advanced = await asyncio.gather(*(
                self.generation(row, node, n=1, seed=seed + 40000*r + 1000*step + 500+i,
                                out=out, name=f"g{r}.{step}.repair{i}", round_id=r, step=True,
                                parents=[node["group"]], ordinal=ordinal+i)
                for i, node in enumerate(retry)
            ))
            replacements = {node["id"]: value[0] for node, value in zip(retry, advanced, strict=True)}
            return [replacements.get(node["id"], node) for node in fresh]

        def accepted(node):
            return (node["boundary"] and bool(splitter(node["text"]))
                    and (node["recent_content"] or node["finished"] or not self.a.semantic_steps))

        for r, left in enumerate(range(0, self.a.rounds, interval)):
            ready = [node for node, _ in live if not node["finished"]]
            if not ready:
                break
            depth = min(interval, self.a.rounds-left)
            expand = prior.event(out, f"expand{r}", [gate], phase="controller", round=r,
                                 runnable_branches=len(ready), paragraphs_per_check=depth,
                                 width=self.a.width, fanouts=[self.a.fanout]*len(ready))
            expand["ended"] = monotonic()
            children = await extend(ready, r, 0, self.a.fanout, expand["id"])
            finished = []
            for k in range(1, depth):
                finished.extend(node for node in children if node["finished"] and accepted(node))
                advancing = [node for node in children if not node["finished"] and accepted(node)]
                out["unscored_fragments"] += len(children)-len(advancing)-sum(
                    node["finished"] and accepted(node) for node in children)
                children = await extend(advancing, r, k, 1)
            check = finished + [node for node in children if accepted(node)]
            out["unscored_fragments"] += len(children)-sum(accepted(node) for node in children)
            if not check:
                break
            vk = f"v{r}"
            at = monotonic()
            scores = await self.verification(row, check, out, vk, r, ordinal, True)
            out["feedback_wait_ms"] += (monotonic()-at)*1000
            ranked = [(node, value) for node, value in live if node["finished"]]
            ranked.extend(zip(check, scores, strict=True))
            live = sorted(ranked, key=lambda item: item[1], reverse=True)[:self.a.width]
            leaves.extend(node for node in check if node["finished"])
            gate = f"s{r}"
            select = prior.event(out, gate, [vk], phase="controller", round=r,
                                 selected=[node["id"] for node, _ in live],
                                 all_children=[node["id"] for node in check])
            select["ended"] = monotonic()

        result = live[0][0]
        if not result["finished"]:
            out["selected_hit_round_or_boundary_cap"] = True
            r = self.a.rounds
            result, = await self.generation(row, result, n=1, seed=seed + 900000, out=out,
                                            name="gfinal", round_id=r, step=False,
                                            parents=[gate, result["group"]], ordinal=ordinal)
            gate = "vfinal"
            await self.verification(row, [result], out, gate, r, ordinal, False)
            leaves.append(result)
        else:
            # Keep the selected leaf's generation dependency even if the leaf
            # finished in an earlier search round and survived later rankings.
            end = prior.event(out, "selected_leaf", [gate, result["group"]], phase="controller", round=-1)
            end["ended"] = monotonic()
            gate = "selected_leaf"
        return result, leaves or [result], gate

    async def request(self, *args):
        out = await super().request(*args)
        out["prior_verified_flag"] = out["verified"]
        out["verified"] = verification_complete(out)
        return out


async def serve(a, ready, rows, verifier, warm_rows):
    """Measure open-loop requests after two or more completed representative waves."""
    if a.warm_wave < 1 or a.warm_gap < 0:
        raise ValueError("Warm-up wave size must be positive and its request gap nonnegative.")
    rng = prior.Random(a.arrival_seed)
    endpoints = [(lane["role"], lane["url"]) for lane in ready["lanes"]]
    async with prior.aiohttp.ClientSession(
        timeout=prior.aiohttp.ClientTimeout(total=a.request_timeout),
        connector=prior.aiohttp.TCPConnector(limit=0),
    ) as http:
        runner = DenseSearch(a, ready["lanes"], http, verifier)
        ref = prior.uuid4().hex[:12]
        cold = await prior.metric_snapshot(http, endpoints)
        warm = []
        for start in range(0, len(warm_rows), a.warm_wave):
            now = monotonic()
            wave = warm_rows[start:start+a.warm_wave]
            warm.extend(await asyncio.gather(*(
                runner.request(row, now + i*a.warm_gap, start+i, f"{ref}-warm")
                for i, row in enumerate(wave)
            )))
        before = await prior.metric_snapshot(http, endpoints)
        zero = monotonic()+.35
        offsets = [0.]
        for _ in range(len(rows)-1):
            offsets.append(offsets[-1]+rng.expovariate(a.qps))
        outputs = await asyncio.gather(*(runner.request(row, zero+offsets[i], i, ref)
                                         for i, row in enumerate(rows)))
        after = await prior.metric_snapshot(http, endpoints)
    value = prior.remeasure(outputs, zero, len(ready["requested_gpus"]))
    return dict(zero=zero, offsets_s=offsets, summary=value, rows=outputs, metrics_cold=cold,
                dense_client_sha256=prior.sha(__file__),
                metrics_before=before, metrics_after=after, warm=[
                    dict(id=x["id"], status=x["status"], error=x.get("error"), verified=x["verified"],
                         generator_worker_pairs=[[g.get("p_worker"),g.get("d_worker")]
                                                 for g in x["generations"] if g.get("ended")],
                         verification_workers=[g.get("verifier_index")
                                               for g in x["verifications"] if g.get("ended")])
                    for x in warm])


def main():
    prior.parser = parser
    prior.serve = serve
    # The inherited main records its own SHA. Store this extension's SHA in
    # the suite receipt, without altering the prior artifact or input data.
    prior.main()


if __name__ == "__main__":
    main()
