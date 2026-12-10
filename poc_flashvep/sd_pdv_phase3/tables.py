"""Render matched online results from preserved CSVs without filling missing cells."""

import argparse
import csv
import json
from pathlib import Path


NAMES={
    "ar:agg":"Agg AR DP2","ar:pd":"Native PD AR",
    "sd:agg":"Agg SD DP2","sd:pd":"Native P/DV","sd:dynamic":"Single-weight ring PV/D",
}
ORDER=list(NAMES)


def table(head,body):
    return "\n".join(["| "+" | ".join(head)+" |",
                      "| "+" | ".join("---" for _ in head)+" |",
                      *["| "+" | ".join(str(v) for v in row)+" |" for row in body]])


def v(row,key,scale=1.):
    item=row.get(key)
    return "NOT_MEASURED" if item in ("",None) else format(float(item)*scale,".2f")


def inline(row,stem,quantiles,suffix=""):
    return " / ".join(v(row,f"{stem}_{q}{suffix}") for q in quantiles)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,required=True)
    a=p.parse_args()
    def csv_rows(name):
        with (a.artifacts/name).open() as stream:
            return list(csv.DictReader(stream))
    repeats=csv_rows("repeated_summary.csv")
    online=csv_rows("online.csv")
    matched=json.loads((a.artifacts/"matched_starts.json").read_text())
    write=["# SD-PDV Phase III online tables",
           "Each comparison uses an identical physical GPU pair and request trace within its start. "
           "Latency and rate entries in the repeat tables are medians across server starts. "
           "Counts include each offered request in every repeat. They do not represent distinct prompts.",
           "Burst metrics describe positive gaps between token emissions. SLO goodput uses the full "
           "arrival-to-drain interval. SLO failure counts can overlap."]
    for case,title in [("w1_k5_confirm","Independent K5, 4K/256, 4.50 req/s, GPUs 2–3"),
                       ("w2_k8_confirm","Independent K8, 1K/512, 5.50 req/s, GPUs 6–7")]:
        scope={r["arm"]:r for r in repeats if r["lock"]==case}
        if not scope:
            continue
        write.extend((f"## {title}",table(
            ["Placement","Starts","TTFT p50/p95/p99 (ms)","TPOT p50/p95/p99 (ms/token)",
             "Burst p95/p99 (ms)","E2E p95 (s)","Committed tok/s","Completed req/s",
             "SLO count / offered","SLO goodput (req/s)","Greedy exact / offered"], [
            [NAMES[name],row["starts"],
             inline(row,"ttft_ms",["p50","p95","p99"],"_median"),
             inline(row,"tpot_ms",["p50","p95","p99"],"_median"),
             inline(row,"inter_emission_ms",["p95","p99"],"_median"),
             v(row,"e2e_ms_p95_median",1e-3),v(row,"tok_s_median"),v(row,"req_s_median"),
             f'{row["slo_count"]}/{row["offered"]}',v(row,"goodput_median"),
             f'{row["exact_greedy"]}/{row["offered"]}']
            for name in ORDER if (row:=scope.get(name))
        ])))
        write.append(table(["Start","Evaluation set","Expected arms observed","Best measured Native arm",
                            "PV/D SLO","Native SLO","PV/D goodput","Native goodput"],[
            [r["start"],r["scope"],f'{r["observed_arms"]}/{r["expected_arms"]}',
             NAMES.get(r.get("strongest"),"NOT_MEASURED"),
             f'{r.get("pipeline_slo_count","NOT_MEASURED")}/{r["n"]}',
             f'{r.get("strongest_slo_count","NOT_MEASURED")}/{r["n"]}',
             v(r,"pipeline_goodput"),v(r,"strongest_goodput")]
            for r in matched if r["lock"]==case]))
    sustained=[r for r in online if int(r["offered"])>=256 and
               ("_long_" in r["run"] or r["run"] in ("w1_snapshot_long","w1_snapshot_long_ar"))]
    write.extend(("## Sustained arrivals and drain", table(
        ["Run","Architecture","N","QPS","Arrival window (s)","Completed / exact",
         "TTFT p95 (ms)","TPOT p95 (ms/token)","E2E p95 (s)","Committed tok/s",
         "Completion rate during arrivals", "Client backlog slope (req/s)",
         "SLO attainment (count/N)","SLO goodput (req/s)"],
        [[r["run"],r["layout"],r["offered"],r["qps"],v(r,"offered_arrival_s"),
          f'{r["completed"]} / {r["exact_ar"] or "NOT_MEASURED"}',
          v(r,"ttft_ms_p95"),v(r,"tpot_ms_p95"),v(r,"e2e_ms_p95",1e-3),v(r,"tok_s"),
          v(r,"completed_req_s_during_arrivals"),v(r,"unfinished_users_slope_req_s"),
          f'{r["slo_count"]}/{r["offered"]}',v(r,"goodput")] for r in sustained])))
    (a.artifacts/"online_tables.md").write_text("\n\n".join(write)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
