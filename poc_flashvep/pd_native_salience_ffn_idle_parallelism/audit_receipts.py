"""Recompute metrics for all Native HTTP receipts in this campaign."""
import argparse
from pathlib import Path

from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write
from .analyze_native import serve_stats


def audit(root):
    records=[]
    excluded=[]
    for path in sorted(root.rglob("*.json.gz")):
        value=load_gzip(path)
        rel=str(path.relative_to(root))
        if not {"summary","zero","rows","server_sha256"}<=value.keys():
            excluded.append(rel)
            continue
        stats=serve_stats(value)
        if stats["offered"]!=len(value["rows"]):
            raise ValueError(f"Offered request count mismatch: {rel}")
        records.append(dict(path=rel,sha256=sha(path),offered=stats["offered"],
                            completed=stats["completed"],decode_pass=stats["decode_pass"],
                            joint_pass=stats["joint_pass"]))
    return dict(receipts=len(records),offered=sum(x["offered"] for x in records),
                completed=sum(x["completed"] for x in records),
                records=records,non_http_schema=excluded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    write(a.out,audit(a.evidence))


if __name__=="__main__":
    main()
