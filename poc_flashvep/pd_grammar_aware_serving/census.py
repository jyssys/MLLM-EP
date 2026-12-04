"""Replay actual output token IDs through the same XGrammar matcher."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from transformers import AutoConfig,AutoTokenizer
import xgrammar as xgr

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.serve import sha,write


def qstats(values):
    return {q:percentile(values,p) for q,p in
            (("p50",.50),("p95",.95),("p99",.99),("max",1.))}


def runs(mask):
    size=0
    result=[]
    for flag in [*mask,False]:
        if flag:
            size+=1
        elif size:
            result.append(size)
            size=0
    return result


def one(matcher,bitmask,tokens,vocab):
    counts=[]
    jumped=[]
    mask_ms=[]
    seen=[]
    for token in tokens:
        start=perf_counter_ns()
        apply=matcher.fill_next_token_bitmask(bitmask,0)
        mask_ms.append((perf_counter_ns()-start)/1e6)
        bits=bitmask.numpy().view(np.uint32)
        valid=int(np.bitwise_count(bits).sum()) if apply else vocab
        if not matcher.accept_token(int(token)):
            raise ValueError(f"Actual token {token} rejected at {len(counts)}")
        counts.append(valid)
        seen.append(token)
        if matcher.is_terminated():
            break
        s=matcher.find_jump_forward_string()
        jumped.append(len(s.encode("utf-8")) if s else 0)
    return dict(counts=counts,string_jump_bytes_after_token=jumped,
                full_token_replay=len(seen)==len(tokens),
                mask_cpu_ms=qstats(mask_ms),singleton_runs=runs([x==1 for x in counts]))


def aggregate(rows):
    eligible=[r for r in rows if r.get("full_token_replay")]
    tokens=sum(len(r["counts"]) for r in eligible)
    singleton=sum(sum(n==1 for n in r["counts"]) for r in eligible)
    runs_=[n for r in eligible for n in r["singleton_runs"]]
    jump=[n for r in eligible for n in r["string_jump_bytes_after_token"] if n]
    run_coverage=sum(n for n in runs_ if n>=2)
    return dict(requests=len(rows),fully_replayed=len(eligible),tokens=tokens,singleton=singleton,
                singleton_ratio=singleton/tokens if tokens else None,
                singleton_runs=len(runs_),singleton_run_lengths=qstats(runs_),
                multi_token_run_coverage=run_coverage/tokens if tokens else None,
                jump_candidate_states=len(jump),jump_candidate_bytes=qstats(jump),
                compile_cpu_ms=qstats([r["compile_cpu_ms"] for r in eligible]))


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("raw","manifest","model","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--compact",action="store_true",help="Only use with compact-native raw output.")
    a=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    vocab=AutoConfig.from_pretrained(a.model,local_files_only=True).vocab_size
    ti=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=vocab)
    compiler=xgr.GrammarCompiler(ti,cache_enabled=True,max_threads=8)
    bitmask=xgr.allocate_token_bitmask(1,vocab)
    data={r["id"]:r for r in json.loads(a.manifest.read_text())["rows"]}
    with gzip.open(a.raw,"rt") as stream:
        results=json.load(stream)
    if results["manifest_sha256"]!=sha(a.manifest):
        raise ValueError("Captured traffic and manifest do not match.")
    rows=[]
    for r in results["rows"]:
        identity=data[r["id"]]
        if not r.get("structured"):
            continue
        entry=dict(id=r["id"],dataset=r["dataset"],split=identity["split"],
                   correct_schema=r.get("schema_pass",False),input_tokens=r["input_tokens"])
        rows.append(entry)
        try:
            schema=json.dumps(identity["schema"])
            before=perf_counter_ns()
            ctx=compiler.compile_json_schema(schema,any_whitespace=not a.compact,
                                              separators=(",",":") if a.compact else None)
            entry["compile_cpu_ms"]=(perf_counter_ns()-before)/1e6
            matcher=xgr.GrammarMatcher(ctx)
            entry["output_tokens"]=len(r["branches"][0]["token_ids"])
            entry.update(one(matcher,bitmask,r["branches"][0]["token_ids"],vocab))
        except Exception as exc:
            entry["error"]=str(exc)[:400]
    stats=aggregate(rows)
    stats["groups"]={k:aggregate([r for r in rows if r["dataset"]==k])
                     for k,n in Counter(r["dataset"] for r in rows).items() if n}
    write(a.out,dict(scope="OFFLINE_REPLAY_OF_NATIVE_OUTPUTS",stats=stats,rows=rows,
                     raw_sha256=sha(a.raw),manifest_sha256=sha(a.manifest),vocab_size=vocab,
                     stop_tokens=ti.stop_token_ids,compact=a.compact,
                     limitation="Byte candidates overlap across states. They are not executed forward skips."))
    print(json.dumps(stats))


if __name__=="__main__":
    main()
