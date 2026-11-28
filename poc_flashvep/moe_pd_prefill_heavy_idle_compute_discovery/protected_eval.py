"""Reduce paired decode-protected trials and expose all charged handoff waits."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
import re

from ..pd_resource_complementary_parallelism.analysis_native import counter_metric, describe, read_jsonl, summarize
from .baselines import paired


def late_gap_alignment(rows):
    finished = sorted(r["p_finish"] for r in rows if "p_finish" in r)
    out = {}
    for label,is_helper in (("helper",True),("native_handoff",False)):
        categories = {name:{"gaps":0,"overlaps_p_completion":0} for name in ("normal","slow")}
        for request in rows:
            if (request["execution"]=="D_local_prefill")!=is_helper:
                continue
            for index,(first,second) in enumerate(zip(request["token_times"],request["token_times"][1:])):
                if index<8:
                    continue
                elapsed = 1e3*(second-first)
                key = "slow" if elapsed>6.0 else "normal" if 3.2<elapsed<=5.0 else None
                if key:
                    i = bisect_left(finished,first)
                    categories[key]["gaps"] += 1
                    categories[key]["overlaps_p_completion"] += int(i<len(finished) and finished[i]<=second)
        out[label] = categories
    return out


def admission(root, path):
    data = summarize(root, path)
    rows = [r for r in read_jsonl(path.with_name("requests.jsonl")) if r["status"]=="OK"]
    helpers = [r for r in rows if r["execution"]=="D_local_prefill"]
    transfers = [r for r in rows if "p_finish" in r]
    data["route_reasons"] = dict(Counter(r.get("gate_reason","unmarked") for r in rows))
    data["service"] = {}
    for name, selected in (("helper",helpers),("native_handoff",transfers)):
        data["service"][name] = {
            "count":len(selected),
            **describe("d_http_ms",[1000*(r["finish"]-r["d_submit"]) for r in selected]),
            **describe("ttft_ms",[r["arrival_ttft_ms"] for r in selected]),
            **describe("tpot_ms",[r["tpot_ms"] for r in selected if r["itl_ms"]]),
            **describe("itl_ms",[v for r in selected for v in r["itl_ms"]]),
        }
    data["handoff_hold"] = describe("ms",[1000*(r["d_submit"]-r["p_finish"]) for r in transfers])
    forwarded = [r for r in rows if "d_client_forwarded" in r]
    data["decode_reader_ipc"] = {
        "count":len(forwarded),
        **describe("submit_ms",[1000*(r["d_submit"]-r["d_client_forwarded"]) for r in forwarded]),
        **describe("finish_ms",[1000*(r["finish"]-r["d_stream_finish"]) for r in forwarded]),
    }
    data["helper_http_overlap_pairs"] = sum(
        h["d_submit"]<r["finish"] and r["d_submit"]<h["finish"] for h in helpers for r in transfers)
    data["helper_token_overlap_pairs"] = sum(
        h["d_submit"]<r["token_times"][-1] and r["first_token"]<h["finish"]
        for h in helpers for r in transfers)
    data["late_client_gap_alignment_diagnostic"] = late_gap_alignment(rows)
    data["engine_mean"] = {}
    data["nixl_p_writer_bytes"] = counter_metric(data,"P","nixl_bytes_transferred_sum")
    data["nixl_p_writer_count"] = counter_metric(data,"P","nixl_bytes_transferred_count")
    for key,metric in (("tpot","request_time_per_output_token_seconds"),("tbt","inter_token_latency_seconds")):
        count = counter_metric(data,"D",metric+"_count")
        total = counter_metric(data,"D",metric+"_sum")
        data["engine_mean"][key] = {"count":count,"ms":1000*total/count if count and total is not None else None}
    return data


def matched_routes(base_path, method_path):
    natives = {r["id"]:r for r in read_jsonl(base_path/"requests.jsonl") if r["status"]=="OK"}
    routed = [r for r in read_jsonl(method_path/"requests.jsonl") if r["status"]=="OK" and r["id"] in natives]
    result = {}
    for name, is_helper in (("native_handoff",False),("helper",True)):
        chosen = [r for r in routed if (r["execution"]=="D_local_prefill")==is_helper]
        exact = sum(natives[r["id"]]["tokens"]==r["tokens"] for r in chosen)
        group = {"n":len(chosen),"full_output_agrees":exact}
        for label, matching in (("native",[natives[r["id"]] for r in chosen]), ("candidate",chosen)):
            group[label] = {
                **describe("ttft_ms",[r["arrival_ttft_ms"] for r in matching]),
                **describe("tpot_ms",[r["tpot_ms"] for r in matching if r["itl_ms"]]),
                **describe("itl_ms",[v for r in matching for v in r["itl_ms"]]),
            }
        result[name] = group
    return result


def reduce(root, comparisons):
    cached = {}
    rows = []
    for baseline, candidate in comparisons:
        for label in (baseline,candidate):
            if label not in cached:
                cached[label] = admission(root,root/label/"run.json")
        base, method = cached[baseline],cached[candidate]
        contract = ("trace_sha256","qps","natural","slo","cache_gib_per_device","batch_tokens","apc","chunked",
                    "periodic_host_sampling","nixl_transport","split_decode_reader")
        mismatch = [key for key in contract if base.get(key)!=method.get(key)]
        if mismatch:
            raise ValueError(f"Pair {baseline} and {candidate} differs on {mismatch}")
        assessment = paired(base,method)
        gain = assessment["relative"]["ttft_ms_p95"]
        rows.append({"baseline":baseline,"candidate":candidate,"n":method["count"],"qps":method["qps"],
                     "performance_target":bool(assessment["decode_pass"] and gain is not None and gain<=-.15),
                     "matched_routes":matched_routes(root/baseline,root/candidate),
                     **assessment})
    return {"comparisons":rows,"cases":cached}


def confirmation_pairs(root):
    arms = {}
    for path in sorted(root.glob("*/run.json")):
        match = re.fullmatch(r"([ab])_(\d+_\d+)_[123]",path.parent.name)
        if match:
            arms.setdefault(match[2],{"a":[],"b":[]})[match[1]].append(path.parent.name)
    return [(baseline,candidate) for tag,phase in arms.items() for candidate in phase["b"]
            for baseline in [*phase["a"],f"credit_{tag}"] if (root/baseline/"run.json").is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root",type=Path,required=True)
    parser.add_argument("--pair",nargs=2,action="append",metavar=("NATIVE","METHOD"))
    parser.add_argument("--confirmation",action="store_true",help="Read ABA/BAB confirmation and matched credit arms")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if bool(args.pair)==args.confirmation:
        parser.error("Provide explicit pairs or select the confirmation naming scheme")
    pairs = confirmation_pairs(args.raw_root) if args.confirmation else args.pair
    if not pairs:
        parser.error("No complete paired cases were found")
    data = reduce(args.raw_root,pairs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2)+"\n")
    for comparison in data["comparisons"]:
        row = data["cases"][comparison["candidate"]]
        relative = {k: round(100*v,2) if v is not None else None for k,v in comparison["relative"].items()}
        print(comparison["candidate"], relative, "decode", comparison["decode_pass"],
              "N",row["ok"],"helpers",row["deflected_count"],"hold p95",row["handoff_hold"]["ms_p95"],
              "decode_slo",row["decode_slo_ok"],"HTTP overlaps",row["helper_http_overlap_pairs"])


if __name__=="__main__":
    main()
