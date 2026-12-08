"""Make the manuscript's Markdown tables from compact Native CSV receipts."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def value(row, key, scale=1):
    val = row.get(key)
    return f"{float(val)*scale:,.3f}" if val not in (None,"") else "—"


def brief(row, include_n=False):
    label = f'{row["pair"].upper()} {row["dataset"]} B{row["width"]}/K{row["gap"]} @{row["qps"]}'
    return label + (f' N{row["offered"]}' if include_n else "")


def table(title, fields, rows):
    yield f"## {title}\n"
    if not rows:
        yield "적격 결과가 아직 없다.\n"
        return
    yield "| " + " | ".join(fields) + " |"
    yield "| " + " | ".join(["---"]*len(fields)) + " |"
    for row in rows:
        yield "| " + " | ".join(str("—" if k in (None,"") else k).replace("|","\\|") for k in row) + " |"
    yield ""


def aggregate(rows, keys, numerics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for group in groups.values():
        q = [r for r in group if r.get("warm_jit_qualified","True")=="True"]
        a = {k:group[0][k] for k in keys}
        for k in numerics:
            vv = [float(r[k]) for r in q if r.get(k)]
            a[k] = median(vv) if vv else None
        a.update(starts=len(q),registered=len(group),first=group[0])
        out.append(a)
    return out


METRICS = ("ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","recorded_G_tok_s","final_p95_ms",
           "decode_pct","interactive_pct","reasoning_pct","verified_goodput","correct_goodput","accuracy_pct")
METRIC_TITLES = ("TTFT p95 (ms)","TPOT p95 (ms/token)","TBT p99 (ms)","G tok/s","Final p95 (s)",
                 "Decode (%)","I (%)","R (%)","Verified GP","Correct GP","Accuracy (%)")
FRAME = ("pair","dataset","width","gap","qps","gpus","physical_gpus","offered","mode")


def render(folder, link):
    pairs = [read(folder/name) for name in ("02_two_gpu.csv","03_three_gpu.csv")]
    held = read(folder/"05_static_heldout.csv")
    final = [r for panel in pairs for r in panel if r["mode"] in ("final","confirm") and r.get("offered")]
    matched_starts = {(r["scope"],r["cell"]) for r in held if r["all_registered_runtime_qualified"]=="True"}
    comparable = [r for r in final if (r["scope"],r["cell"]) in matched_starts]
    screened = [r for panel in pairs for r in panel if r["mode"]=="screen"]
    yield "# Method III: Native Static PDV Main Tables\n"
    yield f"전체 [CSV와 원본 지문]({link})에 개발, Profile 및 Final의 범위를 기록한다."
    yield "표 2와 3의 수치는 적격 Warm/JIT 독립 시작의 중앙값이다. 서로 다른 시작의 요청을 합쳐 p95를 다시 계산하지 않았다."
    yield "등록 배치를 모두 측정하지 못한 시작은 중앙값 대조에서 제외했다. 측정한 Arm과 실패는 CSV에 보존했다."
    yield "—는 미측정 또는 해당 없음이다. Gold Answer와 SLO의 분모에 실패 및 미완료 요청을 포함했다."
    yield "Goodput은 answers/s다. 내부 Decode 통과와 공동 I를 나눈다."
    yield ""

    work_keys=("initial_input_mean","initial_input_p95","selected_output_mean","selected_output_p95",
               "total_generated_recorded_mean","verification_candidates_mean","verification_input_with_verdict_mean")
    regular = read(folder/"01_workload.csv")
    chosen = [r for r in regular if r["mode"] in ("final","confirm") and r["architecture"] in ("Agg DP2","Agg DP3")]
    if not chosen:
        chosen = [r for r in regular if r["mode"]=="screen" and r["architecture"] in ("Agg DP2","Agg DP3")]
    arm_keys = (*FRAME,"decision_sha256","architecture")
    w = aggregate(chosen,arm_keys,(*work_keys,"unique"))
    yield from table("1. Workload characterization",
        ["Workload","GPU","Split","Starts","Unique","Offered","G input mean/p95","Selected output mean/p95",
         "Total G/request","V candidates/request","V input/request"],
        [[brief(r),r["gpus"],r["mode"],r["starts"],str(int(r["unique"])),r["offered"],
          f"{value(r,work_keys[0])} / {value(r,work_keys[1])}",
          f"{value(r,work_keys[2])} / {value(r,work_keys[3])}",*(value(r,k) for k in work_keys[4:])]
         for r in w])

    for g,panel in enumerate(pairs,2):
        pool = [r for r in comparable if int(r["gpus"])==g] if final else [r for r in screened if int(r["gpus"])==g]
        measured = [r for r in pool if r.get("offered")]
        rows = aggregate(measured,arm_keys,METRICS)
        yield from table(f"{g}. {g}GPU architecture comparison",
            ["Workload","Split","Placement","Warm starts",*METRIC_TITLES],
            [[brief(r,True),r["mode"],r["architecture"],f'{r["starts"]}/{r["registered"]}',
              *(value(r,k,.001 if k=="final_p95_ms" else 1) for k in METRICS)] for r in rows])

    common = read(folder/"04_best_by_metric.csv")
    kt = ("best_ttft","best_tpot","best_tbt","best_final","best_interactive","best_correct_goodput")
    yield from table("4. Best measured architecture per metric",
        ["Native start","Workload","GPU","All arms measured","TTFT","TPOT","TBT","Final","I","Eligible correct GP"],
        [[r["scope"],brief(r),r["gpus"],r["budget_complete"],*(r[k] for k in kt)]
         for r in common if any(f["scope"]==r["scope"] for f in final) or not final])

    yield from table("5. Static method on new held-out problems",
        ["Native start","Workload","GPU","Objective","Selected","Restricted eligible best","TTFT (ms)",
         "TPOT (ms/token)","TBT (ms)","Final p95 (s)","Joint I (%)","R (%)","Verified GP","Correct GP","Accuracy (%)"],
        [[r["scope"],brief(r),r["gpus"],r["objective"],r["selected"],r["best_fixed"],
          *(value(r,k,.001 if k=="final_p95_ms" else 1) for k in
            ("ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","final_p95_ms","interactive_pct",
             "reasoning_pct","verified_goodput","correct_goodput","accuracy_pct"))] for r in held])

    yield from table("6. Static Worker allocation",
        ["Native start","Workload","Family","Objective","Initial","Selected","Final p95 (s)",
         "Initial final p95 (s)","Decode (%)","Verified GP","Accuracy (%)"],
        [[r["scope"],brief(r),r["family"],r["objective"],r["initial"],r["selected"],
          value(r,"final_p95_ms",.001),value(r,"initial_p95_ms",.001),value(r,"decode_pct"),
          value(r,"verified_goodput"),value(r,"accuracy_pct")] for r in read(folder/"06_worker_allocation.csv")])

    profile = read(folder/"07_profile_overhead.csv")
    yield "아래 GPU 비용은 배치 선택과 비율 선택에 공통으로 사용했다. 두 비용으로 나누어 두 번 청구하지 않는다.\n"
    yield "Weight load는 각 Worker 로그의 합이다. 동시에 로딩할 수 있으므로 Startup에 다시 더하지 않는다.\n"
    yield from table("7. Profiling and deployment overhead",
        ["Scope","Model","GPU","Beam / interval","QPS","Mode","Candidates","Submitted","Load sum (s)","Startup (s)",
         "Warm (s)","Replay (s)","Drain (s)","Wall (s)","GPU-s","Selection CPU (ms)",
         "Allocation CPU (ms)","R","I"],
        [[r["scope"],r["pair"],r["gpu_budget"],f'{r["beam_width"]}/{r["interval"]}',r["qps"],r["mode"],
          f'{r["candidates_attempted"]}/{r["candidates_expected"]}',r["submitted_recorded"],
          *(value(r,k) for k in ("logged_worker_weight_load_sum_s","startup_s","warm_s","replay_s","drain_s",
                                "wall_s","gpu_s")),
          value(r,"selection_cpu_s",1000),value(r,"allocation_cpu_s",1000),
          r["selected_R"],r["selected_I"]] for r in profile])

    yield "각 Regret은 해당 지표의 적격 최선과 비교했다. 적격 배치가 없으면 Regret을 정의하지 않는다.\n"
    yield from table("8. Selected architecture and regret",
        ["Native start","Workload","GPU","Objective / policy","Selected","Eligible best","Match",
         "Objective regret (%)","Final p95 regret (%)","Verified GP regret (%)","Correct GP regret (%)",
         "SLO gap (pp)","Eligible / missed in Cal.","Missed eligible selection","All arms qualified"],
        [[r["scope"],brief(r),r["gpus"],f'{r["objective"]} / {r["policy"]}',r["selected"],r["best_fixed"],r["match"],
          *(value(r,k,100) for k in ("regret","final_p95_regret","verified_gp_regret","correct_gp_regret")),
          value(r,"slo_gap_pp"),f'{r["eligible_candidates"]} / {r["calibration_missed_eligible"]}',
          r["missed_eligible_selection"],r["all_registered_runtime_qualified"]]
         for r in read(folder/"08_selection.csv")])

    yield from table("9. Independent Native starts",
        ["Native start","Workload","GPU","Placement","Final p95 (s)","TTFT p95 (ms)",
         "TPOT p95 (ms/token)","TBT p99 (ms)","Joint I (%)","R (%)","Correct GP","Accuracy (%)","Warm/JIT"],
        [[r["scope"],brief(r,True),r["gpus"],r["architecture"],
          *(value(r,k,.001 if k=="final_p95_ms" else 1) for k in ("final_p95_ms","ttft_p95_ms",
             "tpot_p95_ms","tbt_p99_ms","interactive_pct","reasoning_pct","correct_goodput","accuracy_pct")),
          r["warm_jit_qualified"]] for r in read(folder/"09_repeated_starts.csv")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--link",default="../pdv_static_adaptive_placement/artifacts")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    report = "\n".join(render(a.tables,a.link)).rstrip("\n")
    if a.out:
        with a.out.open("x") as target:
            target.write(report+"\n")
    else:
        print(report)


if __name__=="__main__":
    main()
