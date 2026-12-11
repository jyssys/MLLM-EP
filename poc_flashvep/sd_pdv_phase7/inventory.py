"""Add Phase VII locks and source split receipts to the raw evidence index."""

import argparse
from pathlib import Path

from ..sd_pdv_phase6 import inventory as base


def extra_paths(raw):
    for pattern in ("jobs/*/spawn.json","runs/b_eval_*.deployment.json",
                    "datasets/*","grouped_long_r2/**/*","frozen_inputs_r2/**/*",
                    "sealed/**/*","track_a/*.json","track_a_final/*",
                    "evaluation_final/*","acceptance_oracle_final.json",
                    "burner_final.json","preservation_final.json"):
        yield from (p for p in raw.glob(pattern) if p.is_file())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base.main()
    with (a.out/"phase7_evidence_sha256.tsv").open("x") as f:
        f.write("path\tbytes\tsha256\n")
        for path in sorted(set(extra_paths(a.raw))):
            f.write(f"{path.relative_to(a.raw)}\t{path.stat().st_size}\t{base.stream_hash(path)}\n")


if __name__=="__main__":
    main()
