"""Hash raw evidence and export a prompt-free research release."""

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase6.inventory import reservations
from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from ..sd_pdv_phase7.evaluation import csv_write


def active_overlaps(leases):
    by_gpu=defaultdict(list)
    for r in leases:
        lo,hi=r["start_epoch"],r["experiment_end_epoch"]
        if lo is not None and hi is not None and lo<hi:
            for gpu in map(int,r["gpus"].split(",")):
                by_gpu[gpu].append((lo,hi,r["scope"]))
    violations=[]
    for gpu,rows in sorted(by_gpu.items()):
        end=0.
        previous=None
        for lo,hi,scope in sorted(rows):
            if lo<end:
                violations.append(dict(gpu=gpu,earlier=previous,later=scope,overlap_s=min(hi,end)-lo))
            if hi>end:
                end,previous=hi,scope
    return violations


def inventory(raw,out):
    leases=list(reservations(raw))
    groups=defaultdict(float)
    for row in leases:
        plan=read(raw/"plans"/(row["scope"]+".json"))
        row["track"]=plan.get("track","unregistered")
        start,end=row["start_epoch"],row["reservation_end_epoch"]
        row["reservation_gpu_hours"]=((end-start)*row["n_gpus"]/3600 if start and end else 0.)
        groups[row["track"]]+=row["experiment_gpu_hours"]
    csv_write(out/"gpu_reservations.csv",leases)
    started=[r for r in leases if r["start_epoch"] is not None and r["experiment_end_epoch"] is not None]
    write(out/"gpu_hours.json",dict(
        experiment=sum(r["experiment_gpu_hours"] for r in leases),
        reservation=sum(r["reservation_gpu_hours"] for r in leases),by_track=groups,
        measurement_wall_span_hours=(max(r["experiment_end_epoch"] for r in started)
                                     -min(r["start_epoch"] for r in started))/3600 if started else 0.,
        completed_or_failed_reservations=len(started),active_reservation_overlaps=active_overlaps(leases)))
    entries=[]
    for file in sorted((raw/"plans").glob("*.results.jsonl")):
        scope=file.name.removesuffix(".results.jsonl")
        for line in file.read_text(encoding="utf-8").splitlines():
            entries.append(dict(scope=scope)|json.loads(line))
    csv_write(out/"invocations.csv",entries)
    write(out/"registered_plans.json",
          {f.stem:read(f) for f in sorted((raw/"plans").glob("*.json"))})
    launches={f.parent.name:read(f) for f in sorted((raw/"jobs").glob("*/spawn.json"))}
    write(out/"registered_launches.json",launches)
    files=[]
    for part in ("plans","leases","jobs","runs","workloads","accounted_final"):
        for path in sorted((raw/part).rglob("*")):
            if path.is_file():
                files.append(path)
    files+=sorted(raw.glob("*.json"))
    table=out/"raw_sha256.tsv"
    with table.open("x",encoding="utf-8") as stream:
        stream.write("path\tbytes\tsha256\n")
        for f in files:
            stream.write(f"{f.relative_to(raw)}\t{f.stat().st_size}\t{digest(f)}\n")
    return len(files)


def public_gate(file,output):
    audit=read(file)
    for row in audit:
        term=row.get("full_token_gate",{})
        errors=term.pop("first_divergences",[])
        term["divergence_count_saved_in_raw"]=len(errors)
        term["first_divergence_summaries"]=[
            dict(request_hash=fingerprint(r.get("id")),step=r.get("step")) for r in errors]
    write(output,audit)


def html_table(inp,out):
    columns=("run","layout","qps","batch_invariant","observer","correctness_only","serving_scope","offered","slo_count",
             "slo_goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95")
    with inp.open(encoding="utf-8") as source:
        rows=list(csv.DictReader(source))
    with out.open("x",encoding="utf-8") as own:
        own.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SD-PDV Phase VIII serving</title>
<style>body{font:15px system-ui;margin:2rem;color:#202638}
table{border-collapse:collapse}td,th{padding:.4rem;text-align:left;border-bottom:1px solid #dde}
tr:nth-child(even){background:#edf1f7}input{font:inherit;margin:.8rem;padding:.4rem}</style>
<h1>SD-PDV Phase VIII measured serving</h1>
<p>Clean, instrumented and batch-invariant cohorts stay separate. Time values are in milliseconds.
Do not rank deployments with a correctness-only run.</p>
<label for="query">Filter by run, layout or mode</label><input id="query" type="search">
<table><thead><tr>""")
        for key in columns:
            own.write("<th>"+html.escape(key.replace("_"," "))+"</th>")
        own.write('</tr></thead><tbody id="rows">')
        for row in rows:
            own.write("<tr>")
            for key in columns:
                value=row.get(key,"")
                if value and (key.endswith("_p95") or key=="slo_goodput"):
                    value=f"{float(value):.3f}"
                own.write("<td>"+html.escape(value)+"</td>")
            own.write("</tr>")
        own.write("""</tbody></table>
<script>
const query=document.getElementById("query");
query.addEventListener("input",()=> {
for (const row of document.getElementById("rows").rows)
  row.hidden=!row.textContent.toLowerCase().includes(query.value.toLowerCase());
});
</script></html>""")


def html_figures(folder):
    with (folder/"index.html").open("x",encoding="utf-8") as stream:
        stream.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SD-PDV Phase VIII figures</title>
<style>body{font:16px system-ui;max-width:65rem;margin:2rem auto;padding:0 1rem;color:#202638}
details{margin:1rem 0;border-bottom:1px solid #dde;padding-bottom:.7rem}
summary{cursor:pointer;font-weight:600}img{max-width:100%;height:auto}</style>
<h1>SD-PDV Phase VIII figures</h1>
<p>Expand a figure for the measured data and its scope. Blank positions have no qualified measurement.
<a href="online_serving.html">Filter the serving table</a>.</p>
""")
        for caption in sorted(folder.glob("*.caption.txt")):
            stem=caption.name.removesuffix(".caption.txt")
            title=stem.replace("_"," ")
            state=" open" if stem=="19_motivation_composite" else ""
            stream.write(f'<details{state}><summary>{html.escape(title)}</summary><figure>'
                         f'<img loading="lazy" src="{html.escape(stem)}.png" alt="{html.escape(title)}">'
                         f'<figcaption>{html.escape(caption.read_text(encoding="utf-8").strip())} '
                         f' <a href="{html.escape(stem)}.pdf">Vector PDF</a></figcaption></figure></details>\n')
        stream.write("</html>\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","out","tables","figures"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--receipt",type=Path,action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True)
    for path in sorted(a.tables.iterdir()):
        if path.name=="qualification_receipts.json":
            public_gate(path,a.out/path.name)
        elif path.suffix in {".csv",".json"}:
            copy2(path,a.out/path.name)
    for path in a.receipt:
        dest=a.out/path.name
        if dest.exists():
            raise FileExistsError(dest)
        copy2(path,dest)
    count=inventory(a.raw,a.out)
    art=a.out/"figures"
    art.mkdir()
    for f in sorted(a.figures.iterdir()):
        if f.suffix in {".png",".pdf",".txt",".csv"}:
            copy2(f,art/f.name)
    html_table(a.tables/"online_serving.csv",art/"online_serving.html")
    html_figures(art)
    write(a.out/"release_sha256.json",[
        dict(name=str(f.relative_to(a.out)),bytes=f.stat().st_size,sha256=digest(f))
        for f in sorted(a.out.rglob("*")) if f.is_file()])
    print("Indexed raw files",count,flush=True)


if __name__=="__main__":
    main()
