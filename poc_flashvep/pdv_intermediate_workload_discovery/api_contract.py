"""Native analogue of the released ThinkPRM API terminal stopping policy."""

import asyncio
from collections import Counter
import json
from time import monotonic

from ..pdv_feedback_aware_placement import verifiers as base
from ..pd_verification_disaggregation.verify import make_steps
from . import think_contract


async def verify(http,lane,tok,row,texts,trace,settings,fixed=None,*,verdict_gate=None):
    if not getattr(settings,"api_terminal_stop",False):
        return await think_contract.verify(http,lane,tok,row,texts,trace,settings,fixed,verdict_gate=verdict_gate)
    if fixed or trace.get("blocking") or verdict_gate is not None:
        raise ValueError("This control is the terminal scoring contract, not step-wise search.")
    # upstream APIThinkPRMVerifier(process_verifier=False), with the same
    # local generation and math scoring across all Native arms.
    inputs=await asyncio.to_thread(lambda:[base.think_input(tok,row,x) for x in texts])
    predecision=tok.encode("\nIs the solution correct?",add_special_tokens=False)
    yes,no=(tok.encode(x,add_special_tokens=False)[-1] for x in (" Yes"," No"))
    stop_ids=tok.encode("</think>",add_special_tokens=False)
    limit=settings.v_max_tokens-20
    if max(map(len,inputs))+limit+len(predecision)+1>settings.v_context:
        raise ValueError("Do not clip the declared context or decision budget.")
    req=dict(model="prm",prompt=inputs,max_tokens=limit,temperature=0.,
        stop=[base.VERDICT_CUE,"</think>"],return_token_ids=True)
    if len(stop_ids)==1:
        req["stop_token_ids"]=stop_ids
    else:
        req["skip_special_tokens"]=False
    trace.update(inputs=inputs,input_tokens=list(map(len,inputs)),num_inputs=len(inputs),
        v_contract="NATIVE_PUBLIC_API_TERMINAL_ANALOGUE",v_submit=monotonic(),
        step_counts=[len(make_steps(t)) for t in texts],v_request_bytes=len(json.dumps(req).encode()))

    async def send(payload):
        async with http.post(lane["url"]+"/v1/completions",json=payload) as result:
            result.raise_for_status()
            blob=await result.read()
        return json.loads(blob),len(blob)

    cot,n0=await send(req)
    trace["v_critique_ready"]=monotonic()
    choices=sorted(cot["choices"],key=lambda x:x["index"])
    def critique_ids(c):
        ids=c["token_ids"]
        return ids[:-1] if ids and len(stop_ids)==1 and ids[-1]==stop_ids[0] else ids
    verified_prompts=[p+critique_ids(c)+predecision for p,c in zip(inputs,choices,strict=True)]
    req2=dict(model="prm",prompt=verified_prompts,max_tokens=1,temperature=0.,allowed_token_ids=[yes,no],
              logprobs=2,logprob_token_ids=[yes,no],return_tokens_as_token_ids=True)
    trace["v_verdict_submit"]=monotonic()
    adjudicated,n1=await send(req2)
    trace["v_ready"]=monotonic()
    verdicts=sorted(adjudicated["choices"],key=lambda x:x["index"])
    details=[base.think_score(c,yes,no) for c in verdicts]
    if len(verdicts)!=len(choices):
        raise ValueError("Native verifier omitted a candidate decision.")
    stop=[c.get("stop_reason") for c in choices]
    trace.update(server_id=cot.get("id"),v_verdict_server_id=adjudicated.get("id"),
        v_usage=cot["usage"],v_verdict_usage=adjudicated["usage"],
        v_finish_reasons=dict(Counter(c["finish_reason"] for c in choices)),
        v_native_stop_reasons=stop,v_api_think_boundary=sum(
            v=="</think>" or isinstance(v,int) and v in stop_ids for v in stop),
        v_output_tokens=cot["usage"]["completion_tokens"]+adjudicated["usage"]["completion_tokens"],
        v_critique_output_lengths=[len(c["token_ids"]) for c in choices],
        v_decision_counts=[d[1] for d in details],v_decisions=[d[0]>=.5 if d[1] else None for d in details],
        v_labels=[base.step_labels(c["text"]) for c in choices],v_outputs=[c["text"] for c in choices],
        v_verdict_outputs=[c["text"] for c in verdicts],v_verdict_inputs=verified_prompts,
        v_verdict_allowed_ids=[yes,no],v_verdict_input_tokens=list(map(len,verified_prompts)),
        v_request_bytes=trace["v_request_bytes"]+len(json.dumps(req2).encode()),v_response_bytes=n0+n1)
    return [d[0] for d in details]
