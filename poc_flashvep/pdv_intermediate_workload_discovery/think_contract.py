"""Run the model-card ThinkPRM contract through the native completion server."""

import asyncio
from collections import Counter
import json
import re
from time import monotonic

from ..pd_verification_disaggregation.verify import make_steps
from ..pdv_feedback_aware_placement import verifiers as prior


MODES=("legacy_forced","aligned_forced","natural","concise")
VERDICT=re.compile(r"Is the solution correct\?\s*(Yes|No)\b",re.I)
OFFICIAL_CUE="\nLet's verify step by step:"


def steps_prompt(tokenizer,question,steps,*,concise=False):
    solution="\n".join(f"Step {k}: {x}" for k,x in enumerate(steps,1))
    task=("You are given a math problem and a proposed step-by-step solution:\n\n"
          f"[Math Problem]\n\n{question}\n\n[Solution]\n\n{solution}\n\n"
          "Review and critique each step in the proposed solution to determine whether each step is correct. "
          "If the solution is incomplete, only verify the provided steps")
    if concise:
        # A separate experimental instruction, not a released short model.
        task+=(". Give a brief justification and a label for each step. Finish with the overall verdict.")
    text=tokenizer.apply_chat_template([{"role":"user","content":task}],tokenize=False,
                                      add_generation_prompt=True)+OFFICIAL_CUE
    return tokenizer.encode(text,add_special_tokens=False)


def parse(text,params,tokenizer):
    labels=prior.step_labels(text)
    verdicts=list(VERDICT.finditer(text))
    # Only the final explicit answer, not an incidental Yes/No in a critique.
    if not verdicts or verdicts[-1].end()<len(text.rstrip())-8:
        return -1.,0,labels,None,False
    verdict=verdicts[-1].group(1).lower()=="yes"
    yes,no=[tokenizer.encode(x,add_special_tokens=False)[-1] for x in (" Yes"," No")]
    p,n,_=prior.think_score(params,yes,no) if params.get("logprobs") else (-1.,0,[])
    consistent=p>=0 and ((p>=.5)==verdict)
    return (p if consistent else float(verdict)),1,labels,verdict,not consistent


async def natural_verify(http,lane,tokenizer,settings,trace,inputs,step_counts):
    if any(len(x)+settings.v_max_tokens>settings.v_context for x in inputs):
        raise ValueError("Declared input plus completion cannot fit the Native verifier context.")
    yes,no=[tokenizer.encode(x,add_special_tokens=False)[-1] for x in (" Yes"," No")]
    request=dict(model="prm",prompt=inputs,max_tokens=settings.v_max_tokens,temperature=0.,
                 logprobs=2,logprob_token_ids=[yes,no],return_token_ids=True,
                 return_tokens_as_token_ids=True)
    trace.update(inputs=inputs,input_tokens=list(map(len,inputs)),num_inputs=len(inputs),
                 step_counts=step_counts,v_submit=monotonic(),
                 v_request_bytes=len(json.dumps(request).encode()))
    async with http.post(lane["url"]+"/v1/completions",json=request) as reply:
        trace["v_headers"]=monotonic()
        reply.raise_for_status()
        content=await reply.read()
    trace["v_ready"]=monotonic()
    body=json.loads(content)
    choices=sorted(body["choices"],key=lambda x:x["index"])
    if len(choices)!=len(inputs) or any("token_ids" not in x for x in choices):
        raise ValueError("Native generation did not return one token trace per critique.")
    labels=[parse(x["text"],x,tokenizer) for x in choices]
    values=[x[0] for x in labels]
    lengths=[len(x["token_ids"]) for x in choices]
    flags=[x.get("finish_reason") for x in choices]
    trace.update(server_id=body.get("id"),v_usage=body.get("usage"),
                 v_output_tokens=body["usage"]["completion_tokens"],
                 v_output_lengths=lengths,v_critique_output_lengths=lengths,
                 v_critique_lengths_include_natural_verdict=True,
                 v_native_finish=flags,v_finish_reasons=dict(Counter(flags)),
                 v_native_stop_reasons=[x.get("stop_reason") for x in choices],
                 v_outputs=[x["text"] for x in choices],v_decision_counts=[x[1] for x in labels],
                 v_labels=[x[2] for x in labels],v_decisions=[x[3] for x in labels],
                 v_binary_fallbacks=sum(x[4] for x in labels),v_response_bytes=len(content),
                 v_first_to_last_unobserved_nonstream=True)
    return values


legacy_verify=prior.verify_other


async def verify(http,lane,tok,row,texts,trace,settings,fixed=None,*,verdict_gate=None):
    mode=getattr(settings,"think_mode",None)
    if not mode or mode=="legacy_forced" or settings.verifier!="think":
        return await legacy_verify(http,lane,tok,row,texts,trace,settings,fixed,verdict_gate=verdict_gate)
    steps=[make_steps(t) for t in texts]
    inputs=fixed["inputs"] if fixed else await asyncio.to_thread(lambda:[
        steps_prompt(tok,row["question"],s,concise=mode=="concise") for s in steps])
    if mode=="aligned_forced":
        return await legacy_verify(http,lane,tok,row,texts,trace,settings,dict(inputs=inputs),
                                   verdict_gate=verdict_gate)
    return await natural_verify(http,lane,tok,settings,trace,inputs,list(map(len,steps)))
