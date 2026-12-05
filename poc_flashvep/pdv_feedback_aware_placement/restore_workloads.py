"""Recreate a cohort from its published selection receipt and exact source file."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import sha
from .workloads import convert, read


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipts",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    receipt=json.loads(a.receipts.read_text())[a.name]
    if sha(a.source)!=receipt["source_sha256"]:
        raise ValueError("The supplied dataset is not the pinned source.")
    original=read(a.source)
    rows=[]
    for item in receipt["rows"]:
        j=item["source_row"]
        row=convert(receipt["task"],original[j],j)
        if (row["id"],row["question_sha256"])!=(item["id"],item["question_sha256"]):
            raise ValueError(f"Problem identifier or hash does not match source row {j}.")
        row["seed"]=item["seed"]
        rows.append(row)
    manifest={k:v for k,v in receipt.items() if k not in ("rows","manifest_sha256")}
    manifest["rows"]=rows
    payload=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    if sha256(payload).hexdigest()!=receipt["manifest_sha256"]:
        raise ValueError("The reconstructed manifest is different from the execution receipt.")
    with a.out.open("xb") as f:
        f.write(payload)


if __name__=="__main__":
    main()
