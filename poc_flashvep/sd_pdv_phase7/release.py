"""Prepare a compact report release. Keep prompt and token payloads local."""

import argparse
from collections import defaultdict
import csv
import html
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase6.inventory import reservations
from .common import digest, fingerprint, read, write


def publish_file(f,out):
    p=out/f.name
    if p.exists():
        raise FileExistsError(p)
    copy2(f,p)


def online_html(online,out):
    keys=("case","group","layout","starts","slo_counts","total_offered",
          "attainment","goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95")
    with online.open() as f:
        rows=list(csv.DictReader(f))
    with out.open("x",encoding="utf-8") as f:
        f.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Phase VII online serving</title>
<style>body{font:15px system-ui;margin:2rem;color:#19273c}
table{border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #dde}th{text-align:left}
input{font:inherit;padding:6px;width:30rem}tr:nth-child(even){background:#edf2f8}</style>
<h1>Phase VII measured serving results</h1>
<p>Each row summarizes completed deployment starts. Goodput uses the registered SLO.</p>
<label for="pick">Filter by case or layout</label> <input id="pick" type="search">
<table><thead><tr>""")
        for k in keys:
            f.write("<th>"+html.escape(k.replace("_"," "))+"</th>")
        f.write("</tr></thead><tbody id=\"data\">")
        for row in rows:
            f.write("<tr>")
            for k in keys:
                text=row.get(k,"")
                if k in {"attainment","goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95"} and text:
                    text=f"{float(text):.3f}"
                f.write("<td>"+html.escape(text)+"</td>")
            f.write("</tr>")
        f.write("""</tbody></table>
<script>
const input=document.getElementById("pick");
input.addEventListener("input",()=> {
const q=input.value.toLowerCase();
for (const row of document.getElementById("data").rows) {
row.hidden=!row.textContent.toLowerCase().includes(q);
}
});
</script></html>""")


def public_exactness(path,out):
    records=[]
    for row in read(path):
        mismatches=row.get("first_divergences",[])
        public={k:v for k,v in row.items() if k!="first_divergences"}
        public["divergences"]=[dict(request_hash=fingerprint(r["id"]),step=r["step"])
                               for r in mismatches]
        records.append(public)
    write(out/"same_tp_correctness_public.json",dict(raw_sha256=digest(path),checks=records))


def track_hours(raw):
    by=defaultdict(float)
    for s in reservations(raw):
        plan=read(raw/"plans"/(s["scope"]+".json"))
        by[plan.get("track","unregistered")]+=s["experiment_gpu_hours"]
    return dict(by)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","out","figures","inventory","online"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--file",type=Path,action="append",default=[])
    p.add_argument("--gate",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    for f in a.file:
        publish_file(f,a.out)
    if a.gate:
        public_exactness(a.gate,a.out)
    for f in a.inventory.iterdir():
        if f.is_file():
            publish_file(f,a.out)
    figures=a.out/"figures"
    figures.mkdir()
    for f in a.figures.iterdir():
        if f.suffix in {".png",".pdf",".txt"}:
            publish_file(f,figures)
    online_html(a.online,figures/"online_results.html")
    write(a.out/"track_gpu_hours.json",track_hours(a.raw))
    receipt=[dict(name=str(f.relative_to(a.out)),bytes=f.stat().st_size,sha256=digest(f))
             for f in sorted(a.out.rglob("*")) if f.is_file()]
    write(a.out/"release_checksums.json",receipt)
    print("Release files",len(receipt),"bytes",sum(x["bytes"] for x in receipt),flush=True)


if __name__=="__main__":
    main()
