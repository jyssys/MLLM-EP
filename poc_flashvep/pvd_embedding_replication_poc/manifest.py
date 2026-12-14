"""Checksum immutable raw evidence and the compact public release."""

import argparse
from pathlib import Path

from ..sd_pdv_phase7.common import digest, write
from .campaign import RAW


def inventory(root):
    paths=[root/'campaign_start.json']
    for part in ('jobs','plans','leases','runs'):
        paths.extend(p for p in (root/part).rglob('*') if p.is_file())
    return sorted({p for p in paths if p.is_file()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    a=p.parse_args()
    raw=RAW/'raw_sha256.tsv'
    with raw.open('x') as f:
        f.write('sha256\tbytes\tpath\n')
        for path in inventory(RAW):
            f.write(f'{digest(path)}\t{path.stat().st_size}\t{path.relative_to(RAW)}\n')
    files=[p for p in sorted(a.results.rglob('*')) if p.is_file()]
    write(a.results/'artifact_manifest.json',dict(raw_root=str(RAW),raw_ledger=str(raw),
           raw_ledger_sha256=digest(raw),files={str(p.relative_to(a.results)):digest(p) for p in files},
           excluded_from_git='Prompt and output arrays, CUDA traces, storage pointers, and burner logs.'))


if __name__=='__main__':
    main()
