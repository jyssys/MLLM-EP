"""Preserve prompt-free results, source digests, and the GPU ledger."""

import argparse
import csv
from html import escape
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.archive import inventory


def html_figures(folder):
    with (folder/"index.html").open("x",encoding="utf-8") as stream:
        stream.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SD-PDV Phase IX figures</title>
<style>
body{font:16px system-ui;max-width:68rem;margin:2rem auto;padding:0 1rem;color:#243347}
details{margin:1rem 0;border-bottom:1px solid #dde;padding-bottom:.7rem}
summary{cursor:pointer;font-weight:600}img{max-width:100%;height:auto}
</style>
<h1>SD-PDV Phase IX figures</h1>
<p>Read each caption for its measurement scope.
  <a href="online_serving.html">Filter the serving table</a> or
  <a href="08_adaptive_budget.html">inspect the sampled scheduler timeline</a>.</p>
""")
        for file in sorted(folder.glob("*.caption.txt")):
            stem=file.name.removesuffix(".caption.txt")
            name=escape(stem)
            title=escape(stem.replace("_"," "))
            caption=escape(file.read_text(encoding="utf-8").strip())
            stream.write(f'<details><summary>{title}</summary><figure>'
                         f'<img loading="lazy" src="{name}.png" alt="{title}">'
                         f'<figcaption>{caption} <a href="{name}.pdf">Vector PDF</a>'
                         '</figcaption></figure></details>\n')
        stream.write("</html>\n")


def html_table(source,out):
    columns=("run","layout","method","k","qps","policy","holdout","batch_invariant",
             "correctness_only","offered","slo_count","slo_goodput","ttft_ms_p95",
             "tpot_ms_p95","e2e_ms_p95","request_burst_p95_ms_p95")
    with source.open(encoding="utf-8") as inp, out.open("x",encoding="utf-8") as stream:
        stream.write("""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SD-PDV Phase IX serving</title>
<style>
body{font:15px system-ui;margin:2rem;color:#243347}
table{border-collapse:collapse}td,th{padding:.4rem;text-align:left;border-bottom:1px solid #dde}
tr:nth-child(even){background:#edf1f7}input{font:inherit;margin:.8rem;padding:.4rem}
</style>
<h1>SD-PDV Phase IX measured serving</h1>
<p>Do not mix correctness-only, observer, or development runs into held-out rankings.
TPOT uses milliseconds per committed token. Goodput uses requests per second.</p>
<label for="query">Filter by text</label><input id="query" type="search">
<table><thead><tr>""")
        for key in columns:
            stream.write("<th>"+escape(key.replace("_"," "))+"</th>")
        stream.write('</tr></thead><tbody id="rows">\n')
        for row in csv.DictReader(inp):
            values=[row.get(k,"") for k in columns]
            stream.write("<tr>"+"".join("<td>"+escape(v)+"</td>" for v in values)+"</tr>\n")
        stream.write("""</tbody></table>
<script>
const q=document.getElementById("query");
q.addEventListener("input",()=> {
  for (const row of document.getElementById("rows").rows)
    row.hidden=!row.textContent.toLowerCase().includes(q.value.toLowerCase());
});
</script></html>""")


def prior_comms(previous, dest):
    keep={"confirm_bridge_1k1024_r2","dflash_k15_32k64_initial_only_bi"}
    with (previous/"communication_requests.csv").open(encoding="utf-8") as fp:
        rows=[r|dict(source_phase="VIII",phase9_scope="REUSED_QUALIFIED_PRIOR_MEASUREMENT")
              for r in csv.DictReader(fp) if r["run"] in keep and r["evidence"].startswith("QUALIFIED_")]
    csv_write(dest,rows or [dict(phase9_scope="UNMEASURED")])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","tables","figures","previous","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--receipt",type=Path,action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True)
    for path in sorted(a.tables.iterdir())+a.receipt:
        if path.suffix in {".csv",".json"}:
            target=a.out/path.name
            if target.exists():
                raise ValueError(f"Duplicate release receipt: {target.name}")
            copy2(path,target)
    count=inventory(a.raw,a.out)
    roots=sorted(p for p in a.raw.iterdir() if p.is_dir() and
                (p.name.startswith("frozen_") or p.name.startswith("mixed_")))
    with (a.out/"input_bank_sha256.tsv").open("x",encoding="utf-8") as stream:
        stream.write("path\tbytes\tsha256\n")
        for root in roots:
            for f in sorted(root.rglob("*.json")):
                stream.write(f"{f.relative_to(a.raw)}\t{f.stat().st_size}\t{digest(f)}\n")
    prior_comms(a.previous,a.out/"communication_requests.csv")
    # The independent host/CUDA observer cannot produce a physical D/V
    # boundary. Keep these reused rows separate from its timestamps.
    figs=a.out/"figures"
    figs.mkdir()
    for f in sorted(a.figures.iterdir()):
        if f.suffix in {".pdf",".png",".txt",".html"}:
            copy2(f,figs/f.name)
    html_figures(figs)
    html_table(a.out/"online_serving.csv",figs/"online_serving.html")
    write(a.out/"release_sha256.json",[dict(name=str(f.relative_to(a.out)),bytes=f.stat().st_size,
           sha256=digest(f)) for f in sorted(a.out.rglob("*")) if f.is_file()])
    print("Raw file checksums:",count,flush=True)


if __name__=="__main__":
    main()
