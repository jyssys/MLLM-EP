"""Run live reasoning search against native vLLM and save timed dependency edges."""
import argparse
import asyncio
from collections import defaultdict
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from random import Random
import re
from time import monotonic, time
from uuid import uuid4

import aiohttp
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot, prefill, prompt_hash
from ..pd_tts_salience_workload_reduction.quality import canonical_math, math_ok
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import Runner, final_answer, remeasure
from ..pd_verification_disaggregation.verify import SYSTEM, encode, make_steps, score


MATH = SYSTEM
SCIENCE = "Reason step by step. End with the answer option letter in \\boxed{}."
CODE = "Write an executable Python 3 program for standard input and output. Put the program in a single Python code block."


def messages(row):
    system = {"gpqa": SCIENCE, "livecodebench": CODE}.get(row["task"], MATH)
    return [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}]


def chat(tok, messages, *, generate=True, thinking=False):
    if not getattr(tok, "chat_template", None):
        return tok.encode(messages[1]["content"] + "\n\nSolution:\n", add_special_tokens=True)
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=generate,
                                   enable_thinking=thinking, return_dict=False)


def grade(text, row, thinking):
    answer = final_answer(text, thinking)
    if row["task"] == "gpqa":
        if not answer:
            visible = text.rsplit("</think>", 1)[-1] if not thinking or "</think>" in text else ""
            match = re.search(r"(?:final answer|answer)\s*[:=]\s*\(?([ABCD])\)?\.?\s*$", visible, re.I)
            answer = match[1] if match else None
        return answer, bool(answer and answer.upper() == row["answer"])
    if row["task"] == "livecodebench":
        from .sandbox import check_python
        return None, check_python(text, row["public_tests"])
    if answer is None and not thinking and " ки" in text:
        matches=re.findall(r"The answer is\s*:?\s*([^\n]+)",text,flags=re.I)
        if matches:
            answer=canonical_math(matches[-1].split(" ки",1)[0].strip().removesuffix("."))
    return answer, math_ok(answer, row["answer"], False)


def event(out, name, parents, **values):
    item = dict(id=name, parents=list(dict.fromkeys(parents)), started=monotonic(), **values)
    out["dag"].append(item)
    return item


def choose_feedback_priority(enabled,blocking,inflight,now):
    ordinary=[now-start for start,urgent in inflight.values() if not urgent]
    oldest=max(ordinary,default=0.)
    urgent=enabled and blocking and len(ordinary)==len(inflight) and oldest<8.
    return -int(urgent),oldest,len(ordinary)


class VerdictAdmission:
    """Bound high-priority verdict groups and require ordinary progress between them."""

    def __init__(self):
        self.active = False
        self.ordinary_completed = 0
        self.last_grant_after = -1

    @contextmanager
    def request(self, blocking, candidates, inflight):
        admitted = (blocking and 1 <= candidates <= 4 and len(inflight) > 1 and not self.active
                    and self.ordinary_completed > self.last_grant_after)
        if admitted:
            self.active = True
            self.last_grant_after = self.ordinary_completed
        try:
            yield -int(admitted)
        finally:
            if admitted:
                self.active = False


class Search(Runner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.v_feedback_active=defaultdict(dict)
        self.v_verdict_gates=defaultdict(VerdictAdmission)

    async def wait_before_colocated_v(self,lane,trace):
        """Bound a host admission delay; this does not predict GPU readiness."""
        budget=self.a.v_defer_d_active_ms
        if not budget:
            return
        colocated=[d["index"] for d in self.d if d["gpu"]==lane["gpu"]]
        if not colocated:
            return
        start=monotonic()
        stop=start+budget/1000
        active=lambda:sum(self.active[k] for k in colocated)
        trace["v_gate_d_streams_at_entry"]=active()
        while active() and (left:=stop-monotonic())>0:
            await asyncio.sleep(min(.001,left))
        trace["v_gate_wait_ms"]=(monotonic()-start)*1000
        trace["v_gate_dispatched_while_d_active"]=bool(active())

    async def generation(self, row, node, *, n, seed, out, name, round_id, step, parents, ordinal,
                         fixed_length=None):
        at = out["scheduled"]
        cache_salt = out["tag"]
        req_id = f"{cache_salt}-{name}"
        preferred = node.get("affinity")
        d = self.choose(self.d, ordinal, preferred) if preferred and self.a.sticky else self.choose(self.d, ordinal)
        p = self.choose(self.p, ordinal, preferred) if self.p else None
        prompt = row["prompt"] + node["ids"]
        local_append = bool(p and self.a.append_local and node["ids"] and preferred
                            and d["gpu"] in preferred and len(prompt)>self.a.block
                            and self.active[d["index"]] <= self.a.append_max_active)
        if local_append:
            p = None
        bound = self.a.context - len(prompt) - 1
        if bound <= 0:
            raise ValueError("Generator context exhausted")
        limit = fixed_length if fixed_length is not None else min(
            bound, self.a.step_tokens if step else self.a.max_tokens)
        body = dict(model="poc", prompt=prompt, n=n, seed=seed, temperature=self.a.temperature,
                    top_p=.95, top_k=20, max_tokens=limit, ignore_eos=fixed_length is not None,
                    stream=True, return_token_ids=True, stream_options={"include_usage": True},
                    cache_salt=cache_salt)
        marker=" ки" if self.a.verifier=="llama" else "\n\n"
        if step and fixed_length is None:
            body.update(stop=[marker], include_stop_str_in_output=True)
        ge = event(out, name, parents, phase="generation", round=round_id, parent_branch=node["id"],
                   prompt=prompt, input_tokens=len(prompt), is_step=step, seed=seed, emissions=[],
                   local_append=local_append,
                   p_gpu=p["gpu"] if p else None, d_gpu=d["gpu"],
                   p_worker=p["index"] if p else None, d_worker=d["index"])
        out["generations"].append(ge)
        if p:
            self.active[p["index"]] += 1
            try:
                descriptor = await prefill(self.http, p, body, req_id, ge)
                ge["kv_descriptor_bytes"] = len(json.dumps(descriptor).encode())
            finally:
                self.active[p["index"]] -= 1
        else:
            descriptor = None
        if descriptor and n > 1:
            start = asyncio.get_running_loop().create_future()
            a, b = {}, {}
            ge["emissions"].extend((a, b))
            first = asyncio.create_task(self.emit(d, dict(body, n=1, kv_transfer_params=descriptor),
                                                  0, at, req_id + "-seed", a, start))
            second = None
            try:
                if await start:
                    second = asyncio.create_task(self.emit(d, dict(body, n=n-1, seed=seed+1),
                                                           1, at, req_id + "-siblings", b))
                generated = sum(await asyncio.gather(*([first, second] if second else [first])), [])
            finally:
                for task in (first, second):
                    if task is not None and not task.done():
                        task.cancel()
                await asyncio.gather(*(x for x in (first, second) if x is not None), return_exceptions=True)
        else:
            emission = {}
            ge["emissions"].append(emission)
            if descriptor:
                body.update(kv_transfer_params=descriptor)
            generated = await self.emit(d, body, 0, at, req_id, emission)
        ge["ended"] = monotonic()
        ge["branches"] = [f"{name}.{i}" for i in range(len(generated))]
        ge["output_lengths"] = [len(b["token_ids"]) for b in generated]
        children = []
        for b, branch_id in zip(generated, ge["branches"], strict=True):
            b.update(id=branch_id, parent_id=node["id"], round=round_id, group=name)
            out["branches"].append(b)
            children.append(dict(id=branch_id, group=name, text=node["text"] + b["text"],
                                 lineage=node.get("lineage",branch_id),
                                 ids=node["ids"] + b["token_ids"], affinity=[d["gpu"]],
                                 finished=b["finish_reason"] == "stop" and b["stop_reason"] != marker,
                                 boundary=b["stop_reason"] == marker or b["finish_reason"] == "stop",
                                 recent_content=any(c.isalnum() for c in b["text"].removesuffix(marker)),
                                 capped=b["finish_reason"] == "length"))
        return children

    async def verification(self, row, nodes, out, name, round_id, ordinal, blocking, *, fixed=None):
        ve = event(out, name, [n["group"] for n in nodes], phase="verification", round=round_id,
                   branches=[n["id"] for n in nodes], blocking=blocking)
        out["verifications"].append(ve)
        ve["v_prepare"] = monotonic()
        affinity = list({tuple(g) for node in nodes for g in node.get("affinity", [])})
        selected = self.v if self.a.v_gpu is None else [l for l in self.v if self.a.v_gpu in l["gpu"]]
        if not selected:
            raise ValueError("The requested V GPU is not resident in this placement.")
        lane = self.choose(selected, ordinal, [list(g) for g in affinity])
        ve.update(v_gpu=lane["gpu"], verifier_index=lane["index"], v_type=self.a.verifier)
        self.active[lane["index"]] += len(nodes)
        try:
            if self.a.verifier in ("prm", "llama"):
                if fixed:
                    inputs, counts = fixed["inputs"], fixed["step_counts"]
                else:
                    if self.a.verifier == "llama":
                        from .verifiers import llemma_input, llemma_steps
                        steps = [llemma_steps(n["text"]) for n in nodes]
                        inputs = await asyncio.to_thread(lambda: [
                            llemma_input(self.prm_tokenizer, row["question"], s) for s in steps])
                    else:
                        steps = [make_steps(n["text"]) for n in nodes]
                        inputs = await asyncio.to_thread(lambda: [
                            encode(self.prm_tokenizer, row["question"], s) for s in steps])
                    counts = list(map(len, steps))
                if max(map(len, inputs)) > self.a.v_context:
                    raise ValueError("Verifier context exceeded without truncation")
                ve.update(inputs=inputs, v_request_bytes=len(json.dumps(dict(model="prm", input=inputs,
                                                                           task="token_classify", use_activation=True)).encode()))
                await self.wait_before_colocated_v(lane,ve)
                if lane["index"] in self.v_batchers:
                    scores=await self.v_batchers[lane["index"]].request(inputs,counts,ve)
                else:
                    scores=await score(self.http, lane, inputs, counts, ve)
                ve["step_rewards"] = scores
                values = [min(p[1] for p in s) for s in scores]
            else:
                from .verifiers import verify_other
                if self.a.v_salt:
                    ve["v_cache_salt"]=out["tag"]
                in_flight=self.v_feedback_active[lane["index"]]
                now=monotonic()
                # Avoid admitting repeated higher-priority groups while an
                # ordinary request ages. This is not a GPU preemption guarantee.
                priority,oldest,ordinary=choose_feedback_priority(self.a.v_feedback_priority,blocking,in_flight,now)
                ve.update(v_priority=priority,v_oldest_ordinary_s=oldest,v_ordinary_inflight=ordinary)
                key=(out["tag"],name)
                in_flight[key]=(now,priority<0)
                gate=self.v_verdict_gates[lane["index"]] if self.a.v_verdict_priority else None
                try:
                    values=await verify_other(self.http,lane,self.prm_tokenizer,row,
                                              [n["text"] for n in nodes],ve,self.a,fixed,
                                              verdict_gate=(gate,in_flight) if gate else None)
                    if gate and ve.get("v_verdict_priority")==0:
                        gate.ordinary_completed += 1
                finally:
                    del in_flight[key]
            ve["scores"] = values
            ve["ended"] = monotonic()
            return values
        finally:
            self.active[lane["index"]] -= len(nodes)

    async def search(self, row, out, ordinal):
        root = dict(id="root", ids=[], text="", group="arrival", finished=False)
        seed = row["seed"]
        search_alg=("bon" if self.a.terminal_every and ordinal%self.a.terminal_every==0 else self.a.algorithm)
        out["search_algorithm"]=search_alg
        if search_alg in ("cot", "bon"):
            g = await self.generation(row, root, n=1 if search_alg == "cot" else self.a.width,
                                      seed=seed, out=out, name="g0", round_id=0, step=False,
                                      parents=["arrival"], ordinal=ordinal)
            if search_alg == "cot":
                return g[0], g, "g0"
            values = await self.verification(row, g, out, "v0", 0, ordinal, False)
            return g[max(range(len(values)), key=values.__getitem__)], g, "v0"

        live = [(root, 0.)]
        leaves = []
        gate = "arrival"
        for r in range(self.a.rounds):
            candidates = [node for node, _ in live if not node["finished"]]
            if not candidates:
                break
            indices = [v for _, v in live]
            spread = max(indices) - min(indices)
            # Dynamic proxy: use two complete paragraphs for a stable ranking.
            # Reduce to one and retain a wider frontier if the scores cluster.
            granularity = 1
            next_width = self.a.width
            if self.a.algorithm=="dynamic" and spread>=.15:
                granularity=1 if r==0 else 2
                next_width=max(1,self.a.width//2)
            elif self.a.algorithm=="varying":
                granularity=1+r%2
            elif self.a.algorithm=="branching":
                granularity=1
            fanouts=[self.a.fanout for _ in candidates]
            if self.a.algorithm=="branching" and r:
                candidate_scores={n["id"]:s for n,s in live}
                fanouts=[min(4, self.a.fanout*2) if candidate_scores[n["id"]]<.60 else self.a.fanout
                         for n in candidates]
            expand = event(out, f"expand{r}", [gate], phase="controller", round=r,
                           runnable_branches=len(candidates), paragraphs_per_check=granularity,
                           width=next_width, fanouts=fanouts)
            expand["ended"] = monotonic()
            children = sum(await asyncio.gather(*(
                self.generation(row, node, n=fanouts[i], seed=seed + 1000*r + 10*i,
                                out=out, name=f"g{r}.{i}", round_id=r, step=True,
                                parents=[expand["id"], node["group"]], ordinal=ordinal+i)
                for i, node in enumerate(candidates))), [])
            if self.a.semantic_steps:
                # Markdown-only paragraphs, e.g. a horizontal rule, do not add
                # a reasoning step. Continue these branches before scoring.
                repair = [n for n in children if not n["recent_content"] and n["boundary"] and not n["finished"]]
                out["formatting_continuations"] += len(repair)
                replacements = await asyncio.gather(*(
                    self.generation(row,n,n=1, seed=seed+1000*r+750+i,out=out,
                                    name=f"g{r}.repair{i}",round_id=r,step=True,
                                    parents=[n["group"]],ordinal=ordinal+i) for i,n in enumerate(repair)))
                changed = {n["id"]: v[0] for n,v in zip(repair,replacements,strict=True)}
                children = [changed.get(n["id"],n) for n in children]
            if granularity == 2:
                continuing = [node for node in children if node["boundary"] and not node["finished"]
                              and (node["recent_content"] or not self.a.semantic_steps)]
                second = await asyncio.gather(*(
                    self.generation(row, node, n=1, seed=seed + 1000*r + 500+i, out=out,
                                    name=f"g{r}.more{i}", round_id=r, step=True,
                                    parents=[node["group"]], ordinal=ordinal+i)
                    for i, node in enumerate(continuing)))
                if self.a.semantic_steps:
                    second = [[s if s["recent_content"] else original]
                              for s,original in zip((xs[0] for xs in second),continuing,strict=True)]
                children = [node for node in children if node not in continuing] + sum(second, [])
            splitter=make_steps
            if self.a.verifier=="llama":
                from .verifiers import llemma_steps
                splitter=llemma_steps
            accepted = [node for node in children if node["boundary"] and splitter(node["text"])
                        and (node["recent_content"] or not self.a.semantic_steps)]
            out["unscored_fragments"] += len(children) - len(accepted)
            if not accepted:
                break
            wait = monotonic()
            verify = f"v{r}"
            values = await self.verification(row, accepted, out, verify, r, ordinal, True)
            out["feedback_wait_ms"] += (monotonic()-wait) * 1000
            ranked = sorted([x for x in live if x[0]["finished"]] + list(zip(accepted, values, strict=True)),
                            key=lambda x: x[1], reverse=True)
            if self.a.algorithm=="diverse":
                groups={}
                rest=[]
                for item in ranked:
                    lineage=item[0]["lineage"]
                    if lineage not in groups:
                        groups[lineage]=item
                    else:
                        rest.append(item)
                ranked=list(groups.values())+rest
            live=ranked[:next_width]
            select = event(out, f"s{r}", [verify], phase="controller", round=r,
                           selected=[n["id"] for n, _ in live], all_children=[x["id"] for x in children])
            select["ended"] = monotonic()
            gate = select["id"]
            leaves.extend(x for x in accepted if x["finished"])
        result = live[0][0]
        if not result["finished"]:
            out["selected_hit_round_or_boundary_cap"] = True
            suffix = await self.generation(row, result, n=1, seed=seed+50000, out=out,
                                           name="gfinal", round_id=self.a.rounds, step=False,
                                           parents=[gate, result["group"]], ordinal=ordinal)
            result = suffix[0]
            await self.verification(row, [result], out, "vfinal", self.a.rounds, ordinal, False)
            gate = "vfinal"
            leaves.append(result)
        return result, leaves or [result], gate

    async def request(self, row, at, i, tag):
        await asyncio.sleep(max(0., at-monotonic()))
        out = dict(id=row["id"], task=row["task"], tag=f"{tag}-{i}", scheduled=at, sent=monotonic(),
                   input_tokens=len(row["prompt"]), prompt_sha256=prompt_hash(row["prompt"]), seed=row["seed"],
                   branches=[], verifications=[], generations=[], dag=[], feedback_wait_ms=0.,
                   early_v_calls=0, unscored_fragments=0, verified=False, status="FAILED",
                   search_rounds=0, discarded_tokens=0, formatting_continuations=0)
        ev = event(out, "arrival", [], phase="controller", round=-1)
        ev["ended"] = ev["started"]
        try:
            async with asyncio.timeout(self.a.request_timeout):
                result, leaves, parent = await self.search(row, out, i)
            finish = event(out, "answer", [parent], phase="controller", round=self.a.rounds,
                           selected=result["id"])
            finish["ended"] = finish["started"]
            out.update(final_ms=(finish["ended"]-at)*1000, selected_text=result["text"],
                       selected_tokens=len(result["ids"]), selected_capped=result.get("capped", False),
                       search_rounds=sum(x["id"].startswith("expand") for x in out["dag"]),
                       discarded_tokens=max(0, sum(len(b["token_ids"]) for b in out["branches"])-len(result["ids"])))
            answer, correct = await asyncio.to_thread(grade, result["text"], row, self.a.thinking)
            candidate_good = [correct if x is result else (await asyncio.to_thread(
                grade, x["text"], row, self.a.thinking))[1] for x in leaves]
            invalid = sum(not n for v in out["verifications"] for n in v.get("v_decision_counts", []))
            out.update(status="OK", answer=answer, correct=correct, any_correct=any(candidate_good),
                       first_correct=candidate_good[0], invalid_verifier_decisions=invalid,
                       verified=self.a.algorithm != "cot" and invalid==0)
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"[:1600]
        # Successful online completion excludes the offline gold judge.
        out["done"] = finish["ended"] if "final_ms" in out and out["status"] == "OK" else monotonic()
        return out


async def serve(a, ready, rows, verifier, warm_rows):
    rng = Random(a.arrival_seed)
    endpoints = [(l["role"], l["url"]) for l in ready["lanes"]]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.request_timeout),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        runner = Search(a, ready["lanes"], http, verifier)
        ref = uuid4().hex[:12]
        warm = await asyncio.gather(*(runner.request(row, monotonic(), i, f"{ref}-warm")
                                      for i, row in enumerate(warm_rows)))
        before = await metric_snapshot(http, endpoints)
        zero = monotonic()+.35
        offsets = [0.]
        for _ in range(len(rows)-1):
            offsets.append(offsets[-1]+rng.expovariate(a.qps))
        pulses=[]
        async def heartbeat():
            interval=a.client_pulse_ms/1e3
            desired=monotonic()+interval
            while True:
                await asyncio.sleep(max(0.,desired-monotonic()))
                actual=monotonic()
                pulses.append([desired,actual])
                desired=actual+interval
        heartbeat_task=asyncio.create_task(heartbeat()) if a.client_pulse_ms else None
        try:
            outputs = await asyncio.gather(*(runner.request(row, zero+offsets[i], i, ref)
                                             for i, row in enumerate(rows)))
        finally:
            if heartbeat_task:
                heartbeat_task.cancel()
                await asyncio.gather(heartbeat_task,return_exceptions=True)
        after = await metric_snapshot(http, endpoints)
    value = remeasure(outputs, zero, len(ready["requested_gpus"]))
    relaxed = sum(r["status"] == "OK" and r["verified"] and r["correct"] and
                  r["final_ms"] <= 120000 for r in outputs)
    value.update(profile_noninteractive_correct=relaxed,
                 profile_noninteractive_goodput=relaxed / value["duration_s"])
    return dict(zero=zero, offsets_s=offsets, summary=value, rows=outputs, metrics_before=before,
                metrics_after=after, client_pulses=pulses,
                warm=[dict({k: x[k] for k in ("id","status","error") if k in x},
                           generator_worker_pairs=[[g.get("p_worker"),g.get("d_worker")]
                                                   for g in x["generations"]],
                           verification_workers=[g.get("verifier_index") for g in x["verifications"]])
                      for x in warm])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ready", "manifest", "model", "prm", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--warm-manifest", type=Path)
    p.add_argument("--algorithm", choices=("cot", "bon", "beam", "dynamic", "varying", "diverse", "branching"),
                   default="beam")
    p.add_argument("--verifier", choices=("prm", "orm", "think", "llama"), default="prm")
    p.add_argument("--qps", type=float, default=.65)
    p.add_argument("--temperature", type=float, default=.6)
    p.add_argument("--request-timeout", type=float, default=180.)
    p.add_argument("--client-pulse-ms",type=int,default=0)
    p.add_argument("--v-gpu", type=int, help="Pin V to one already resident worker for interference controls.")
    p.add_argument("--terminal-every",type=int,default=0,
                   help="Use terminal Best-of-N for one in every k arrivals in a mixed Beam workload.")
    for name, value in (("count",32), ("offset",0), ("width",2), ("fanout",2), ("rounds",6),
                        ("context",16384), ("step-tokens",384), ("max-tokens",1024),
                        ("v-context",4096), ("v-max-tokens",1536), ("arrival-seed",902168), ("warm",4),
                        ("lazy-v-token-budget",0), ("lazy-v-wait-ms",0), ("block",128),
                        ("append-max-active",4), ("v-defer-d-active-ms",0)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--think-forced-decision",action="store_true",
                   help="Add a separate one-token Yes/No ThinkPRM verdict after the critique.")
    p.add_argument("--v-salt",action="store_true",
                   help="Treat different user requests as distinct verifier cache namespaces.")
    p.add_argument("--v-feedback-priority",action="store_true",
                   help="Request native V priority for bounded score-dependent groups.")
    p.add_argument("--v-verdict-priority",action="store_true",
                   help="Prioritize only a bounded one-token blocking verdict on the same V worker.")
    p.add_argument("--sticky", action="store_true")
    p.add_argument("--append-local", action="store_true",
                   help="Use native D-local append for a likely hot, short continuation.")
    p.add_argument("--semantic-steps", action="store_true",
                   help="Continue formatting-only paragraphs without treating them as verification steps.")
    return p


def load_cohort(a):
    full = json.loads(a.manifest.read_text())["rows"]
    warm_rows = json.loads(a.warm_manifest.read_text())["rows"] if a.warm_manifest else full[:a.offset]
    rows = full[a.offset:a.offset+a.count]
    if len(rows) != a.count or len(warm_rows) < a.warm:
        raise ValueError(f"Measured prompts {len(rows)}/{a.count} and warm-up prompts {len(warm_rows)}/{a.warm}.")
    warm_rows = warm_rows[-a.warm:] if a.warm else []
    if {r["question_sha256"] for r in rows} & {r["question_sha256"] for r in warm_rows}:
        raise ValueError("Warm-up and measurement must use disjoint problems.")
    return rows,warm_rows


def main():
    p = parser()
    a = p.parse_args()
    if a.v_defer_d_active_ms<0 or (a.v_defer_d_active_ms and a.verifier not in ("prm","llama")):
        p.error("Use a nonnegative V admission budget with a scoring PRM.")
    if a.think_forced_decision and (a.verifier!="think" or a.v_max_tokens<=10):
        p.error("The forced-decision arm requires ThinkPRM and a critique generation budget.")
    if a.terminal_every and (a.terminal_every<2 or a.algorithm!="beam"):
        p.error("A mixed cohort requires Beam and a terminal interval of at least two.")
    if (a.v_salt or a.v_feedback_priority) and a.verifier!="think":
        p.error("This native cache and priority counterfactual is scoped to ThinkPRM.")
    if a.v_verdict_priority and (not a.think_forced_decision or a.v_feedback_priority):
        p.error("Verdict priority requires forced ThinkPRM verdicts and no group priority.")
    ready = json.loads(a.ready.read_text())
    if a.v_verdict_priority and any(("--scheduling-policy","priority") not in set(zip(cmd,cmd[1:]))
                                    for lane in ready["lanes"] if lane["role"]=="v"
                                    for cmd in (lane.get("cmd",[]),)):
        p.error("Run the native V priority scheduler in both arms.")
    try:
        rows,warm_rows=load_cohort(a)
    except ValueError as exc:
        p.error(str(exc))
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    verify = AutoTokenizer.from_pretrained(a.prm, local_files_only=True)
    for r in rows + warm_rows:
        r["prompt"] = chat(tok, messages(r), thinking=a.thinking)
    began,mono = time(),monotonic()
    data = asyncio.run(serve(a, ready, rows, verify, warm_rows))
    data.update(scope="MEASURED_ONLINE_SCREEN", start_epoch=began, end_epoch=time(),
                settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                clock_pair=dict(epoch=began,monotonic=mono),
                client_sha256=sha(__file__), manifest_sha256=sha(a.manifest), ready_sha256=sha(a.ready))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "xt") as f:
        json.dump(data, f, separators=(",", ":"))
    print(json.dumps(data["summary"]), flush=True)


if __name__ == "__main__":
    main()
