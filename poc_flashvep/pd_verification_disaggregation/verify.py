"""Encode the official Qwen process reward prompt and call native pooling."""
from argparse import ArgumentParser
import asyncio
import json
from pathlib import Path
import re
from time import monotonic

import aiohttp
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.serve import sha,write


SEPARATOR="<extra_0>"
SYSTEM="Please reason step by step, and put your final answer within \\boxed{}."


def make_steps(answer):
    text=answer.replace("<think>","").replace("</think>","\n\n")
    # Treat real paragraph boundaries as steps. Do not use answer labels.
    return [x.strip() for x in re.split(r"\n\s*\n",text) if x.strip()]


def encode(tokenizer, question, steps):
    if not steps or any(SEPARATOR in x for x in [question,*steps]):
        raise ValueError("Missing steps or an embedded PRM separator.")
    content=SEPARATOR.join(steps)+SEPARATOR
    msg=[{"role":"system","content":SYSTEM},{"role":"user","content":question},
         {"role":"assistant","content":content}]
    ids=tokenizer.apply_chat_template(msg,tokenize=True,add_generation_prompt=False,return_dict=False)
    sep=tokenizer.convert_tokens_to_ids(SEPARATOR)
    if ids.count(sep)!=len(steps):
        raise ValueError("PRM tokenizer changed the expected separator positions.")
    return ids


async def score(http, lane, inputs, counts, trace):
    trace.update(v_submit=monotonic(),verifier_index=lane["index"],num_inputs=len(inputs),
                 input_tokens=[len(x) for x in inputs],step_counts=counts)
    payload=dict(model="prm",input=inputs,task="token_classify",use_activation=True)
    async with http.post(lane["url"]+"/pooling",json=payload) as reply:
        trace["v_headers"]=monotonic()
        if reply.status!=200:
            raise RuntimeError(f"PRM API {reply.status}: {(await reply.text())[:700]}")
        body=await reply.json()
    trace.update(v_ready=monotonic(),v_usage=body.get("usage"),server_id=body.get("id"))
    values=[r["data"] for r in sorted(body["data"],key=lambda r:r["index"])]
    if len(values)!=len(counts) or any(len(x)!=n or any(len(z)!=2 for z in x)
                                       for x,n in zip(values,counts,strict=True)):
        raise ValueError("Native PRM did not return two scores per expected step.")
    for request in values:
        for p in request:
            if min(p)<0 or max(p)>1 or abs(sum(p)-1)>.02:
                raise ValueError("Native PRM returned values outside the probability contract.")
    return values


class PoolerCoalescer:
    """Combine calls for one verifier until a token budget or a short deadline."""

    def __init__(self,http,lane,token_budget,wait_ms):
        self.http=http
        self.lane=lane
        self.token_budget=token_budget
        self.wait_s=wait_ms/1000
        self.pending=[]
        self.tokens=0
        self.kick=asyncio.Event()
        self.active=None
        self.deliveries=set()

    async def request(self,ids,counts,trace):
        future=asyncio.get_running_loop().create_future()
        trace["v_enqueue"]=monotonic()
        n=sum(map(len,ids))
        self.tokens+=n
        self.pending.append((ids,counts,trace,future,n))
        if self.tokens>=self.token_budget:
            self.kick.set()
        if self.active is None or self.active.done():
            self.active=asyncio.create_task(self.flush())
        return await future

    async def flush(self):
        while self.pending:
            first=self.pending[0][2]["v_enqueue"]
            timeout=max(0.,first+self.wait_s-monotonic())
            if self.tokens<self.token_budget and timeout:
                try:
                    await asyncio.wait_for(self.kick.wait(),timeout)
                except TimeoutError:
                    pass
            ids,counts,batch=[],[],[]
            tokens=0
            while self.pending:
                item=self.pending[0]
                # Permit one intrinsic batch above the threshold. Never drop
                # a scoring input. The native scheduler can split that call.
                if batch and (tokens+item[4]>self.token_budget or len(ids)+len(item[0])>64):
                    break
                self.pending.pop(0)
                batch.append(item)
                ids.extend(item[0])
                counts.extend(item[1])
                tokens+=item[4]
            self.tokens-=tokens
            self.kick.clear()
            # Admission of another batched HTTP call need not wait for this
            # batch to finish. Native V remains responsible for scheduling.
            task=asyncio.create_task(self.deliver(ids,counts,batch,tokens))
            self.deliveries.add(task)
            task.add_done_callback(self.deliveries.discard)

    async def deliver(self,ids,counts,batch,tokens):
        common={}
        try:
            full=await score(self.http,self.lane,ids,counts,common)
            begin=0
            for local,steps,trace,future,_ in batch:
                end=begin+len(local)
                trace.update({k:common.get(k) for k in
                              ("v_submit","v_headers","v_ready","server_id","verifier_index")})
                trace.update(num_inputs=len(local),input_tokens=list(map(len,local)),step_counts=steps,
                             coalesced_requests=len(batch),pooled_input_rows=len(ids),
                             pooled_input_tokens=tokens)
                if not future.done():
                    future.set_result(full[begin:end])
                begin=end
        except Exception as exc:
            for _,_,_,future,_ in batch:
                if not future.done():
                    future.set_exception(exc)


async def smoke(ready, tokenizer):
    lane=next(l for l in ready["lanes"] if l["role"]=="v")
    question="A basket has 2 red apples and 3 green apples. How many apples does it have?"
    solutions=[
        ["There are 2 red apples and 3 green apples.","2 + 3 = 5, so the answer is \\boxed{5}."],
        ["There are 2 red apples and 3 green apples.","2 + 3 = 9, so the answer is \\boxed{9}."],
        ["2 + 3 = 9 because red apples are counted twice.","The basket has \\boxed{5} apples."],
    ]
    ids=[encode(tokenizer,question,x) for x in solutions]
    trace={}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
        batch=await score(http,lane,ids,[2]*len(ids),trace)
        single=[]
        for row in ids:
            single.extend(await score(http,lane,[row],[2],{}))
    dif=max(abs(a-b) for x,y in zip(batch,single,strict=True)
            for v,w in zip(x,y,strict=True) for a,b in zip(v,w,strict=True))
    return dict(question=question,solutions=solutions,input_ids=ids,trace=trace,batch=batch,
                single=single,max_abs_batch_error=dif,
                correct_ranks_above_wrong=batch[0][-1][1]>batch[1][-1][1])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--ready",required=True,type=Path)
    p.add_argument("--prm",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    result=asyncio.run(smoke(json.loads(a.ready.read_text()),
                             AutoTokenizer.from_pretrained(a.prm,local_files_only=True)))
    result.update(ready_sha256=sha(a.ready),revision=a.prm.name,scope="CORRECTNESS_ONLY")
    write(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"input_ids","solutions"}}))


if __name__=="__main__":
    main()
