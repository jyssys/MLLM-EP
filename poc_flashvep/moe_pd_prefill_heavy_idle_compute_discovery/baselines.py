"""Reduce paired MoE Native and elastic controls with explicit EP residency proof."""

import argparse
import json
from pathlib import Path

from ..pd_resource_complementary_parallelism import analysis_native as native


BASELINES = {
    "pd-observer": "B3 Native PD", "pd-observer-retry": "B3 Native PD", "pd-observer-final": "B3 Native PD",
    "b0-dp2-practical": "B0 DP2 B2048", "b0-dp2-budget8192": "B0 DP2 B8192",
    "b0-dp2-controlled": "B0 DP2 controlled", "b1-ep2-practical": "B1 EP2 AGRS",
    "b1-ep2-controlled": "B1 EP2 controlled", "b1-ep2-deepep": "B1 EP2 DeepEP HT",
    "b2-tp2-practical": "B2 TP2", "b2-tp2-controlled": "B2 TP2 controlled",
    "b4-token-suffix": "B4 Token Suffix · first start", "b4-token-suffix-retry": "B4 Token Suffix",
    "b5-deflection": "B5 Whole Deflection",
}
CASES = ("matched_near", "matched_high", "matched_natural")
GIB = 2**30


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def prove_ep(layout):
    entries = (layout or {}).get("R0",())
    if len(entries)!=2:
        return None
    model = [{k:r[k] for k in ("groups","logical_experts","owned_routed_ids_layer0","w13_shape","w2_shape")}
             for r in entries]
    owners = [set(row["owned_routed_ids_layer0"]) for row in model]
    if (not all(len(row["groups"]["ep"]["ranks"])==len(row["groups"]["dp"]["ranks"])==2
                and len(row["groups"]["tp"]["ranks"])==1 and row["groups"]["ep"]["backend"]
                and row["w13_shape"][0]==row["w2_shape"][0]==64 for row in model)
            or owners[0]&owners[1] or owners[0]|owners[1] != set(range(128))):
        return {"verified":False,"rank_metadata":model}
    return {"verified":True,"rank_metadata":model}


def runtime_log_facts(stage):
    facts = {}
    keys = {"cuda_graph_disabled": "Disabling CUDA Graphs", "cuda_graph_capture": "Graph capturing finished",
            "moe_backend": "Unquantized MoE backend", "expert_transport": "all2all manager",
            "flash_attention": "Using FlashAttention version"}
    for path in sorted(stage.glob("[PDR][0-9].log")):
        lines = path.read_text(errors="replace").splitlines()
        found = {label: sorted({line.split(marker,1)[1].strip() for line in lines if marker in line})
                 for label,marker in keys.items()}
        facts[path.name] = {label:rows for label,rows in found.items() if rows}
    return facts


def reduce(root):
    evidence = {"cases":[],"runs":{}}
    for name,display in BASELINES.items():
        run = root/name
        stage = run/"online"
        state = run/"state"
        if not run.is_dir():
            continue
        receipt = read(stage/"moe_layout.json")
        layout = {role:results["results"] for role,results in receipt.items()} if receipt else None
        facts = read(stage/"backend_facts.json")
        detail = {"display":display,"layout":layout,"config":read(stage/"study_config.json"),
                  "runtime_log_facts":runtime_log_facts(stage) if facts is None else facts,
                  "complete":read(state/"complete.json"),"failure":read(state/"failure.json")}
        if name.startswith("b1-"):
            detail["ep2_evidence"] = prove_ep(layout)
        evidence["runs"][name] = detail
        for label in CASES:
            path = stage/label/"run.json"
            if not path.is_file():
                continue
            value = native.summarize(root,path)
            value.update(run=name,display=display)
            if name.startswith("b1-") and not (detail.get("ep2_evidence") or {}).get("verified"):
                value["evidence"] = "DIAGNOSTIC_UNCONFIRMED_EXPERT_TOPOLOGY"
            if (detail.get("ep2_evidence") or {}).get("verified"):
                value["gpm"]["devices"] = {role.replace("/TP","/EP"):samples
                                              for role,samples in value["gpm"]["devices"].items()}
            evidence["cases"].append(value)
    by_case = {item["case"]:item for item in evidence["cases"] if item["display"]=="B3 Native PD"}
    for row in evidence["cases"]:
        reference = by_case.get(row["case"])
        if not reference or row["trace_sha256"]!=reference["trace_sha256"] or row["qps"]!=reference["qps"]:
            continue
        row["strict"] = paired(reference,row)
    return evidence


def paired(base,row):
    keys = ("ttft_ms_p95","tpot_ms_p95","itl_ms_p99","goodput")
    deltas = {key:row[key]/base[key]-1 if row.get(key) is not None and base.get(key) else None for key in keys}
    ident = sum(number==row["token_sequences"].get(key) for key,number in base["token_sequences"].items())
    valid = (row["ok"]==row["count"]==base["count"]==base["ok"] and row["complete_contract"]
             and base["complete_contract"] and row["gpu_uuids"]==base["gpu_uuids"]
             and row["evidence"]==base["evidence"]=="MEASURED_ONLINE")
    decode = (valid and all(deltas[k] is not None and deltas[k]<=.05 for k in keys[1:3])
              and row["decode_slo_ok"]>=base["decode_slo_ok"] and row["decode_slo_ok"]/row["count"]>=.95)
    return {"eligible":valid,"same_greedy_outputs":ident,"relative":deltas,
            "decode_pass":decode,"matching_full_output":ident==base["count"]}


def f(value,digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def report(value):
    text = ["# Native 및 동일 GPU 수의 MoE 온라인 기준선", "",
            "비교군은 GPU5/6과 원본 BF16 Qwen3-30B-A3B를 쓴다. 주 표는 대조마다 별도 서버 시작에서",
            "동일 frozen arrival 및 같은 prompt·Fixed16 출력을 사용한 경우다. P/D KV 48 GiB, DP2 제어",
            "48 GiB/복제본, DP2/EP2 제어 48 GiB/rank, TP2 제어 24 GiB/rank를 사용했다. TP2는",
            "KV head 분할로 24 GiB/rank에서 같은 전체 모델 token 수를 확보한다. DP2 및 EP2는 실제 Decode",
            "일을 양 rank에 나눌 수 있으므로 전체 물리 KV budget과 단일 D의 작업 배치가 다르다.", "",
            "실용 예산은 DP2 64 GiB, EP2 및 TP2 84 GiB다. 각 실측 metadata의 memory·topology 확인값을",
            "아래에 첨부했다. SLO는 TTFT 5,000 ms, TPOT 33 ms 및 관측된 모든 ITL 34 ms다. 질의가",
            "첫 타임스탬프 기준 도착에서 마지막까지 drain하는 실제 시간으로 Joint Goodput을 계산했다.", ""]
    case_names = {"matched_near": "16K/Fixed16 near capacity", "matched_high": "16K/Fixed16 high load",
                  "matched_natural": "Verbatim LongBench prompts, Fixed16"}
    for label in CASES:
        rows = [row for row in value["cases"] if row["case"]==label]
        if not rows:
            continue
        text += [f"## {case_names[label]} · {rows[0]['qps']} req/s", "",
                 "| Configuration | OK/offered | TTFT p95 (s) | TPOT p95 (ms) | ITL p99 (ms) | Decode SLO | Joint req/s | Identical outputs | Strict Decode |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for row in rows:
            strict = row.get("strict",{})
            qualified = ("PASS" if strict["decode_pass"] else "FAIL") if strict.get("eligible") else "—"
            ttft = row["ttft_ms_p95"]
            identity = strict.get("same_greedy_outputs")
            text.append(f"| {row['display']} | {row['ok']}/{row['count']} | {f(ttft/1000 if ttft is not None else None)} "
                        f"| {f(row['tpot_ms_p95'])} | {f(row['itl_ms_p99'])} | {row['decode_slo_ok']}/{row['count']} "
                        f"| {f(row['goodput'])} | {identity if identity is not None else '—'} | {qualified} |")
        text.append("")
    text += ["## Worker weight 및 cache 증거", "",
             "| Configuration | Worker ranks | Weights/rank (GiB) | Actual KV/rank (GiB) | Cache pages/rank | Routed Experts/rank | EP backend |",
             "| --- | ---: | --- | --- | --- | --- | --- |"]
    for run in value["runs"].values():
        ranks = [item for array in (run["layout"] or {}).values() for item in array]
        if not ranks:
            if run["failure"]:
                text.append(f"| {run['display']} · 종료 | — | — | — | — | — | — |")
            continue
        def across(transform):
            return "/".join(map(str,(transform(rank) for rank in ranks)))
        backend = across(lambda rank:rank["groups"]["ep"]["backend"] or "—")
        text.append(f"| {run['display']} | {len(ranks)} | {across(lambda r:f(r['weight_storage_bytes']/GIB,2))} "
                    f"| {across(lambda r:f(r['kv_storage_bytes']/GIB,2))} | {across(lambda r:r['num_gpu_blocks'])} "
                    f"| {across(lambda r:len(r['owned_routed_ids_layer0']))} | {backend} |")
    text += ["", "파라미터의 실제 backing storage와 KV tensor storage를 합산했다. Residual runtime, allocator",
             "reserve 및 device-used 관측은 원자료로 남겼다. True EP2는 TP1/DP2/EP2와 64개씩 서로 겹치지 않는",
             "실제 Expert ID, 실제 all-to-all manager binding을 함께 확인한다.", "",
             "[비교 원시 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/baselines/summary.json)", ""]
    for run in value["runs"].values():
        if any(log.get("cuda_graph_disabled") for log in run["runtime_log_facts"].values()):
            text += [f"{run['display']}에서는 Runtime이 해당 Backend 제약에 따라 CUDA Graph를 비활성화했다. "
                     "표의 해당 arm은 활성화된 다른 실제 Backend와 별도의 native 설정이다.", ""]
    return "\n".join(text)


def plot(data,out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"svg.hashsalt":"moe-idle-native-pareto","svg.fonttype":"none"})
    rows = [r for r in data["cases"] if r["case"]=="matched_high" and r["ok"] and r.get("strict",{}).get("eligible")]
    if not rows:
        return
    fig,axes = plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
    for axis,key,title in zip(axes,("tpot_ms_p95","itl_ms_p99"),("TPOT p95 (ms)","ITL p99 (ms)"),strict=True):
        for row in rows:
            axis.scatter(row["ttft_ms_p95"]/1000,row[key],s=35,marker="o" if row["strict"]["decode_pass"] else "x")
            axis.annotate(row["display"],(row["ttft_ms_p95"]/1000,row[key]),xytext=(3,3),textcoords="offset points",fontsize=7)
        axis.set(xlabel="TTFT p95 (s)",ylabel=title,yscale="log")
        axis.grid(alpha=.2)
    fig.suptitle("Qwen3-30B-A3B · matched 16K / Fixed16, H200 × 2")
    fig.savefig(out/"native_pareto.svg",metadata={"Date":None})
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(13,5.8),layout="constrained")
    names = [row["display"] for row in rows]
    for axis,key,title in zip(axes,("goodput","decode_slo_ok"),("Joint Goodput (req/s)","Absolute Decode SLO passes"),strict=True):
        axis.barh(names,[row[key] for row in rows],color="#326c91")
        axis.set(xlabel=title)
        axis.grid(axis="x",alpha=.2)
    fig.savefig(out/"native_attainment.svg",metadata={"Date":None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--figures",action="store_true")
    args = parser.parse_args()
    data = reduce(args.raw_root)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    if args.report:
        args.report.write_text(report(data))
    if args.figures:
        plot(data,args.out)


if __name__=="__main__":
    main()
