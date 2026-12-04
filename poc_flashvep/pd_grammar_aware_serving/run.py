"""Send an open-loop trace to native structured-output servers."""
from argparse import ArgumentParser
import asyncio
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from time import monotonic,time
from uuid import uuid4

import aiohttp
from jsonschema.validators import validator_for
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.bench import (
    branches, metric_snapshot, prefill, prompt_hash, summarize,
)
from ..pd_tts_salience_workload_reduction.serve import sha
from .workload import grade_tools


def tokenized(tokenizer,messages):
    encoded=tokenizer.apply_chat_template(messages,add_generation_prompt=True,
                                          enable_thinking=False,tokenize=True,return_dict=False)
    return encoded["input_ids"] if isinstance(encoded,dict) else encoded


def grade(row, text):
    if row["schema"] is None:
        return {}
    result=dict(valid_json=False,schema_pass=False)
    try:
        val=json.loads(text)
    except (ValueError,TypeError):
        return result
    result["valid_json"]=True
    result["schema_pass"]=validator_for(row["schema"])(row["schema"]).is_valid(val)
    if row["dataset"]=="bfcl":
        result["function_pass"],result["arguments_pass"]=grade_tools(val,row["expected"])
    return result


def never_started_stats(rows):
    return {k:sum(r.get(k,False) for r in rows)
            for k in ("valid_json","schema_pass","function_pass","arguments_pass")}


def stamp(rows, qps, seed):
    rng=random.Random(seed)
    at=0.
    for i,r in enumerate(rows):
        if i:
            at+=rng.expovariate(qps)
        yield r,at


def combine_metrics(rows,zero):
    # The legacy native API reports cumulative output counts, not token IDs.
    # The inherited summarizer uses only len(token_ids). Keep placeholders
    # out of the evidence, where the original SSE records are preserved.
    scored=[dict(row,branches=[
        dict(branch,token_ids=(None,)*branch["output_tokens"])
        if "token_ids" not in branch else branch
        for branch in row["branches"]]) for row in rows]
    stats=summarize(scored,zero)
    split={}
    for kind in sorted({r["dataset"] for r in scored}):
        cohort=[r for r in scored if r["dataset"]==kind]
        s=summarize(cohort,zero)
        s.update(never_started_stats(cohort))
        s["schema_goodput_whole_cohort_s"]=s["schema_pass"]/stats["duration_s"]
        split[kind]=s
    stats.update(never_started_stats(rows),by_dataset=split)
    return stats


async def sglang_stream(http,lane,body,at,ident,phase,schema):
    sampling=dict(max_new_tokens=body["max_tokens"],temperature=0.,
                  skip_special_tokens=True,ignore_eos=False)
    if schema is not None:
        sampling["json_schema"]=json.dumps(schema,ensure_ascii=False)
    payload=dict(input_ids=body["prompt"],sampling_params=sampling,rid=ident,stream=True)
    trace=[]
    timestamps=[]
    count=0
    text=""
    finished=None
    phase["d_submit"]=monotonic()
    async with http.post(lane["url"]+"/generate",json=payload) as response:
        phase["d_headers"]=monotonic()
        if response.status!=200:
            raise RuntimeError(f"Generation HTTP {response.status}: {(await response.text())[:700]}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            raw=line[5:].strip()
            if raw==b"[DONE]":
                break
            result=json.loads(raw)
            if "error" in result:
                raise RuntimeError(str(result["error"])[:700])
            meta=result["meta_info"]
            count=int(meta["completion_tokens"])
            now=(monotonic()-at)*1000
            trace.append([count,now])
            if count>len(timestamps):
                timestamps.extend([now]*(count-len(timestamps)))
            elif count<len(timestamps):
                del timestamps[count:]
            text=result["text"]
            finished=meta.get("finish_reason")
    phase["d_ready"]=monotonic()
    phase["completion_count_trace"]=trace
    if not timestamps or not finished or finished.get("type")=="abort":
        raise RuntimeError(f"Incomplete native SGLang stream: {finished}")
    phase["d_first"]=at+timestamps[0]/1000
    return [dict(text=text,times=timestamps,output_tokens=count,
                 finish_reason=finished["type"],completion_ms=(phase["d_ready"]-at)*1000)]


async def run(a,ready,rows):
    gens=[x for x in ready["lanes"] if x["role"] in ("agg","d")]
    p=[x for x in ready["lanes"] if x["role"]=="p"]
    active=defaultdict(int)
    tag=uuid4().hex[:10]
    connector=aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector,timeout=aiohttp.ClientTimeout(total=a.timeout)) as http:
        async def request(row, i, at, prefix):
            await asyncio.sleep(max(0.,at-monotonic()))
            phase=dict()
            out=dict(id=row["id"],dataset=row["dataset"],input_tokens=len(row["prompt"]),
                     prompt_sha256=prompt_hash(row["prompt"]),scheduled=at,sent=monotonic(),
                     status="FAILED",branches=[],phase=phase)
            ident=f"{tag}-{prefix}-{i}"
            lane=min(gens,key=lambda l:(active[l["index"]], (l["index"]-i)%len(gens)))
            active[lane["index"]]+=1
            body=dict(model="poc",prompt=row["prompt"],n=1, max_tokens=a.max_tokens,
                      stream=True,stream_options={"include_usage":True},return_token_ids=True,
                      temperature=0.,seed=861523+i,skip_special_tokens=True,ignore_eos=False)
            t0=time()
            try:
                if p:
                    donor=min(p,key=lambda l:active[l["index"]])
                    active[donor["index"]]+=1
                    try:
                        kv=await prefill(http,donor,body,ident,phase)
                    finally:
                        active[donor["index"]]-=1
                    body["kv_transfer_params"]=kv
                constrain=(row["schema"] is not None and a.mode!="plain")
                if a.runtime=="sglang":
                    result=await sglang_stream(http,lane,body,at,ident,phase,
                                               row["schema"] if constrain else None)
                else:
                    if constrain:
                        body["structured_outputs"]={"json":row["schema"]}
                    result=await branches(http,lane,body,0,at,ident,phase)
                out.update(status="OK",branches=result,structured=constrain)
                out.update(grade(row,result[0]["text"]))
            except Exception as exc:
                out["error"]=str(exc)[:750]
            finally:
                active[lane["index"]]-=1
            out.update(done=monotonic(),unix_start=t0)
            return out

        # Warm each server with inputs outside the benchmark. When requested,
        # compile known schemas on the tail rows as a separate control.
        if a.warm:
            warm_rows=list(reversed(rows[-a.warm:]))
            for i,row in enumerate(warm_rows):
                w=row if a.warm_schema else dict(row,schema=None,prompt=a.warm_prompts[i])
                await request(w,i,monotonic(),"warm")
        endpoints=[(x["role"],x["url"]) for x in ready["lanes"]]
        before=await metric_snapshot(http,endpoints)
        zero=monotonic()+.1
        result=await asyncio.gather(*(request(row,i,zero+at,"run")
                                     for i,(row,at) in enumerate(stamp(rows,a.qps,a.arrival_seed))))
        after=await metric_snapshot(http,endpoints)
    return dict(zero=zero, rows=result, summary=combine_metrics(result,zero),
                metrics_before=before,metrics_after=after)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--ready",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("plain","structured"),default="structured")
    p.add_argument("--runtime",choices=("vllm","sglang"),default="vllm")
    p.add_argument("--qps",type=float,default=4)
    p.add_argument("--arrival-seed",type=int,default=715087)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--max-tokens",type=int,default=512)
    p.add_argument("--context",type=int,default=24576)
    p.add_argument("--warm",type=int,default=4)
    p.add_argument("--warm-schema",action="store_true")
    p.add_argument("--timeout",type=float,default=180)
    a=p.parse_args()
    ready=json.loads(a.ready.read_text())
    if a.runtime=="sglang" and any(lane["role"]!="agg" for lane in ready["lanes"]):
        p.error("The legacy SGLang jump-forward baseline is aggregated only.")
    manifest=json.loads(a.manifest.read_text())
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    a.warm_prompts=[tokenized(tokenizer,[{"role":"user","content":
        f"Benchmark warm-up {i}. Count from one to five using words."}]) for i in range(a.warm)]
    rows=[dict(row,prompt=tokenized(tokenizer,row["messages"]))
          for row in manifest["rows"][a.offset:a.offset+a.count]]
    if len(rows)!=a.count:
        raise ValueError("Not enough frozen requests.")
    if any(len(r["prompt"])+a.max_tokens>a.context for r in rows):
        larger=[(r["id"],len(r["prompt"])) for r in rows if len(r["prompt"])+a.max_tokens>a.context]
        raise ValueError(f"Frozen prompts exceed configured maximum context: {larger}")
    clock=time()
    data=asyncio.run(run(a,ready,rows))
    data.update(scope="MEASURED_ONLINE_SCREEN",manifest_sha256=sha(a.manifest),
                ready_sha256=sha(a.ready),client_sha256=sha(__file__),
                model_revision=a.model.name,start_epoch=clock,end_epoch=time(),
                settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
                          if k!="warm_prompts"})
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with gzip.open(a.out,"xt") as stream:
        json.dump(data,stream,separators=(",",":"))
    print(json.dumps({k:v for k,v in data["summary"].items() if k!="by_dataset"}))


if __name__=="__main__":
    main()
