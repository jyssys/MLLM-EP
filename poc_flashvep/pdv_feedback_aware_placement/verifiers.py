"""Call native verifier endpoints without changing their checkpoint weights."""
import asyncio
from collections import Counter
from contextlib import nullcontext
import json
from math import exp
import re
from time import monotonic

from ..pd_verification_disaggregation.verify import make_steps
from .run import chat, messages


def llemma_steps(text):
    chunks = re.split(r"\s*ки\s*|\n\s*\n", text)
    return [y for x in chunks if (y:=re.sub(r"^\s*Step\s+\d+\s*:\s*", "", x, flags=re.I).strip())]


def llemma_input(tok, question, steps):
    body = question + "\n\n" + "\n".join(f"Step {i+1}: {s} ки" for i,s in enumerate(steps))
    ids = tok.encode(body, add_special_tokens=True)
    if ids.count(8094) != len(steps):
        raise ValueError("Expected one Llemma delimiter token per complete step.")
    return ids


def think_input(tok, row, text):
    # Use the training instruction and a numbered solution from ThinkPRM.
    # Change the task noun for out-of-domain checks, without supplying labels.
    problem = {"gpqa": "science question", "livecodebench": "programming problem"}.get(row["task"], "math problem")
    solution = "\n".join(f"Step {i+1}: {s}" for i, s in enumerate(make_steps(text)))
    prompt = (f"You are given a {problem} and a proposed step-by-step solution:\n\n"
              f"[Math Problem]\n\n{row['question']}\n\n[Solution]\n\n{solution}\n\n"
              "Review and critique each step in the proposed solution to determine whether each step is correct. "
              "If the solution is incomplete, only verify the provided steps.")
    return chat(tok, [{"role": "user", "content": prompt}])


def think_score(choice, yes, no):
    rows = choice["logprobs"]
    good, bad = f"token_id:{yes}", f"token_id:{no}"
    matches = []
    for token, probs in zip(rows["tokens"], rows["top_logprobs"], strict=True):
        if token not in (good, bad) or not probs or good not in probs or bad not in probs:
            continue
        diff = max(-75., min(75., probs[good]-probs[bad]))
        matches.append(1. / (1. + exp(-diff)))
    labels=step_labels(choice["text"])
    return (matches[-1] if matches else -1.), len(matches), labels


VERDICT_CUE="Is the solution correct?"


def step_labels(text):
    return [x.lower() for x in re.findall(r"\\boxed\{(correct|incorrect)\}",text,flags=re.I)]


def verdict_prompts(tok, inputs, choices, context):
    cue=tok.encode(VERDICT_CUE,add_special_tokens=False)
    prompts=[]
    for tokens,out in zip(inputs,choices,strict=True):
        produced=out.get("token_ids")
        if produced is None:
            raise ValueError("The critique response did not return exact token IDs.")
        prompt=tokens+produced
        if produced[-3:]!=cue[-3:]:
            prompt+=cue
        if len(prompt)+1>context:
            raise ValueError("The complete critique and verdict exceed the verifier context.")
        prompts.append(prompt)
    return prompts


async def verify_other(http, lane, tok, row, texts, trace, settings, fixed=None, *, verdict_gate=None):
    role = settings.verifier
    forced=getattr(settings,"think_forced_decision",False)
    if fixed:
        inputs = fixed["inputs"]
    elif role == "orm":
        inputs = await asyncio.to_thread(lambda: [
            chat(tok, [*messages(row), {"role": "assistant", "content": x}], generate=False)
            for x in texts])
    else:
        inputs = await asyncio.to_thread(lambda: [think_input(tok, row, x) for x in texts])
    if max(map(len, inputs)) > settings.v_context:
        raise ValueError("Verifier context exceeded without truncation.")
    trace.update(inputs=inputs, input_tokens=list(map(len, inputs)), num_inputs=len(inputs),
                 step_counts=[len(make_steps(x)) for x in texts])
    if role == "orm":
        url = "/pooling"
        payload = dict(model="prm", input=inputs, task="classify", use_activation=False)
    else:
        yes, no = [tok.encode(x, add_special_tokens=False)[-1] for x in (" Yes", " No")]
        url = "/v1/completions"
        payload = dict(model="prm", prompt=inputs, max_tokens=settings.v_max_tokens, temperature=0.,
                       logprobs=2, logprob_token_ids=[yes, no], return_tokens_as_token_ids=True)
        if forced:
            payload=dict(model="prm",prompt=inputs,max_tokens=settings.v_max_tokens-10,temperature=0.,
                         stop=[VERDICT_CUE],return_token_ids=True)
        if trace.get("v_priority"):
            payload["priority"]=trace["v_priority"]
        if "v_cache_salt" in trace:
            payload["cache_salt"]=trace["v_cache_salt"]
    trace.update(v_submit=monotonic(), v_request_bytes=len(json.dumps(payload).encode()))
    async with http.post(lane["url"]+url,json=payload) as reply:
        trace["v_headers"] = monotonic()
        if reply.status != 200:
            raise RuntimeError(f"{role} HTTP {reply.status}: {(await reply.text())[:750]}")
        raw = await reply.read()
    body = json.loads(raw)
    trace.update(v_ready=monotonic(), server_id=body.get("id"), v_usage=body.get("usage"),
                 v_response_bytes=len(raw))
    if role == "orm":
        values = [x["data"] for x in sorted(body["data"], key=lambda x:x["index"])]
        if len(values) != len(inputs) or any(len(x) != 1 for x in values):
            raise ValueError("The ORM must return one trained score per candidate.")
        return [x[0] for x in values]
    choices = sorted(body["choices"], key=lambda x:x["index"])
    if len(choices) != len(inputs):
        raise ValueError("Generative verification did not return every candidate.")
    total_output=body["usage"]["completion_tokens"]
    if forced:
        prompts=verdict_prompts(tok,inputs,choices,settings.v_context)
        request=dict(model="prm",prompt=prompts,max_tokens=1,temperature=0.,allowed_token_ids=[yes,no],
                     logprobs=2,logprob_token_ids=[yes,no],return_tokens_as_token_ids=True)
        for k in ("priority","cache_salt"):
            if k in payload:
                request[k]=payload[k]
        guard=nullcontext(0)
        if verdict_gate is not None:
            gate,inflight=verdict_gate
            trace["v_verdict_other_groups"]=len(inflight)-1
            guard=gate.request(trace["blocking"],len(prompts),inflight)
        with guard as verdict_priority:
            if verdict_priority:
                request["priority"]=verdict_priority
            trace.update(v_critique_ready=trace["v_ready"],v_verdict_submit=monotonic(),
                         v_verdict_priority=request.get("priority",0),
                         v_verdict_input_tokens=list(map(len,prompts)),
                         v_request_bytes=trace["v_request_bytes"]+len(json.dumps(request).encode()))
            async with http.post(lane["url"]+url,json=request) as reply:
                if reply.status!=200:
                    raise RuntimeError(f"Native forced verdict HTTP {reply.status}: {(await reply.text())[:750]}")
                final_raw=await reply.read()
        final=json.loads(final_raw)
        selected=sorted(final["choices"],key=lambda x:x["index"])
        if len(selected)!=len(inputs):
            raise ValueError("The verdict call did not return every candidate.")
        details=[]
        for critique,decision in zip(choices,selected,strict=True):
            score,count,_=think_score(decision,yes,no)
            details.append((score,count,step_labels(critique["text"])))
        total_output+=final["usage"]["completion_tokens"]
        trace.update(v_ready=monotonic(),v_verdict_usage=final["usage"],
                     v_verdict_outputs=[x["text"] for x in selected],
                     v_critique_output_lengths=[len(x["token_ids"]) for x in choices],
                     v_verdict_inputs=prompts,v_verdict_allowed_ids=[yes,no],
                     v_response_bytes=trace["v_response_bytes"]+len(final_raw))
    else:
        details=[think_score(choice,yes,no) for choice in choices]
    trace.update(v_finish_reasons=dict(Counter(c["finish_reason"] for c in choices)),
                 v_output_tokens=total_output,
                 v_first_to_last_unobserved_nonstream=True,
                 v_decision_counts=[r[1] for r in details], v_labels=[r[2] for r in details],
                 v_outputs=[c["text"] for c in choices])
    return [x[0] for x in details]
