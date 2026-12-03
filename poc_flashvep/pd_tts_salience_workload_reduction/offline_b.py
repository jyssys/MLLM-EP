"""Quantify measured draft cost and a separate, retrospective window-fit bound."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from .quality import load_gzip
from .salience import choose
from .serve import sha
from ..pd_prefill_acceleration_composability.benchmark import percentile


def stats(rows, field):
    values=[row[field] for row in rows]
    return dict(n=len(values),mean=mean(values),p50=percentile(values,.5),p95=percentile(values,.95),
                max=max(values))


def compare_chunk(full, chunk, manifest):
    ref={r["id"]:r for r in full["rows"]}
    work={r["id"]:r for r in manifest["rows"]}
    if full["manifest_sha256"]!=chunk["manifest_sha256"]:
        raise ValueError("Draft chunk comparisons must use the same prompt manifest")
    result=[]
    for row in chunk["rows"]:
        source=ref[row["id"]]
        original=work[row["id"]]
        positions=[set(choose(original,.3,"span",x["score"])["kept_original_positions"]) for x in (source,row)]
        quantum=sorted((step["host_ms"] for step in row["bounded_steps"]))
        result.append(dict(id=row["id"],input_tokens=row["input_tokens"],
                           baseline_ms=source["wall_ms"],candidate_ms=row["wall_ms"],
                           lookahead_token_match=source["lookahead_ids"]==row["lookahead_ids"],
                           selected_position_jaccard=len(positions[0]&positions[1])/len(positions[0]|positions[1]),
                           max_score_absolute_difference=max(abs(a-b) for a,b in zip(
                               source["score"],row["score"],strict=True)),quantum_max_ms=max(quantum),
                           quantum_p95_ms=percentile(quantum,.95)))
    return result


def quiet_windows(path):
    reader=gzip.open if path.suffix==".gz" else open
    with reader(path,"rt") as stream:
        return [float(r["end_ms"])-float(r["start_ms"]) for r in csv.DictReader(stream)
                if r["state"]=="D_QUIET"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",type=Path,required=True)
    p.add_argument("--chunk",type=Path,required=True)
    p.add_argument("--large",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--windows",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    raw=[load_gzip(x) for x in (a.full,a.chunk,a.large)]
    arms={}
    baseline="draft_0p6_chunk256_dynamic" if raw[0].get("draft_chunk") else "draft_0p6_whole"
    tested="draft_0p6_chunk256_reserved" if raw[1].get("reserved_cache") else "draft_0p6_chunk256"
    for name,path,data in zip((baseline,tested,"draft_1p7_whole"),
                              (a.full,a.chunk,a.large),raw,strict=True):
        rows=data["rows"]
        result=dict(source_sha256=sha(path),draft_revision=data["draft_revision"],gpu_uuid=data["gpu_uuid"],
                    manifest_sha256=data["manifest_sha256"],max_reserved_gib=max(
                        x["peak_reserved_bytes"] for x in rows)/(1024**3))
        result.update({key:stats(rows,key) for key in ("input_tokens","wall_ms","prefill_enclosure_ms",
                                                      "total_enclosure_ms")})
        only_steps=[x for r in rows for x in r.get("bounded_steps",[])]
        if only_steps:
            result["bounded_steps"]={kind:stats([x for x in only_steps if x["phase"]==kind],"host_ms")
                                     for kind in ("prefill","lookahead")}
        arms[name]=result
    cases=compare_chunk(raw[0],raw[1],json.loads(a.manifest.read_text()))
    screen=[]
    caps={f"{baseline}_p95":arms[baseline]["wall_ms"]["p95"],
          f"{tested}_p95":arms[tested]["wall_ms"]["p95"],
          "draft_0p6_max_segment":max(x["quantum_max_ms"] for x in cases),
          "draft_1p7_whole_p95":arms["draft_1p7_whole"]["wall_ms"]["p95"]}
    for trace in a.windows:
        windows=quiet_windows(trace)
        if not windows:
            continue
        for name,size in caps.items():
            for margin in (0,5,10,20):
                fits=[x for x in windows if x>=size+margin]
                screen.append(dict(trace=str(trace),sha256=sha(trace),cost=name,quantum_ms=size,margin_ms=margin,
                                   total_windows=len(windows),fits=len(fits),fraction=len(fits)/len(windows),
                                   idle_time_fraction=sum(fits)/sum(windows)))
    record=dict(costs=arms,chunk_consistency=cases,window_fit=screen,
                window_fit_scope="OFFLINE_ORACLE using retrospective windows; no job readiness, transfer, "
                                 "memory admission, future window prediction or decode-deadline guarantee")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(record,indent=2)+"\n")
    for key,rows in (("draft_consistency",cases),("quiet_window_fit",screen)):
        if rows:
            with a.out.with_name(key+".csv").open("w",newline="") as stream:
                out=csv.DictWriter(stream,fieldnames=list(rows[0]))
                out.writeheader()
                out.writerows(rows)


if __name__=="__main__":
    main()
