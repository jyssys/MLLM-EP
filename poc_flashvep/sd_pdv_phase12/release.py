"""Archive source and raw receipts. Publish only aggregate evidence and excerpts."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest, read, write
from .analyze import csv_out
from .campaign import RAW, WORK


def core_files(raw,tables):
    files=[]
    for path in ('inputs','runs','jobs','leases','plans'):
        files.extend(f for f in (raw/path).rglob('*') if f.is_file())
    files.extend(f for f in raw.glob('kernel_metadata*') if f.is_file())
    files.extend(f for f in tables.rglob('*') if f.is_file())
    files.extend(f for f in raw.glob('burner_final*.json') if f.is_file())
    files.append(raw/'campaign_start.json')
    return sorted(set(files))


def public_excerpts(source, dest):
    """Keep the full event table private. Keep each plotted interval intact."""
    with source.open() as f:
        data=csv.DictReader(f)
        keep=[r for r in data if r['run'].startswith('replay_matrix_') and r['case']=='short_1x1'
              and r['mode'] in ('DV','C_DV') and r['repeat']=='0']
    if not keep:
        raise ValueError('The public release needs the actual plotted kernel intervals.')
    csv_out(dest,keep)
    return len(keep)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=RAW)
    p.add_argument('--tables',required=True,type=Path)
    p.add_argument('--burner',required=True,type=Path)
    p.add_argument('--publish',required=True,type=Path)
    a=p.parse_args()
    proof=read(a.tables/'preservation.json')
    burner=read(a.burner)
    if not proof['passed'] or sorted(burner['gpu_ids'])!=list(range(8)) or any(
            burner['fresh_token_progress'][str(g)]['generated_tokens']<=0 for g in range(8)):
        raise ValueError('Preservation or the eight-GPU generation gate failed.')
    if read(a.tables/'gate_decision.json')['verdict']=='PENDING_REVIEW':
        raise ValueError('Finish the physical candidate review before release.')
    a.publish.mkdir()
    for f in sorted(a.tables.iterdir()):
        if f.name=='concurrent_kernel_events.csv':
            continue
        if f.is_file():
            copy2(f,a.publish/f.name)
    figures=a.publish/'figures'
    figures.mkdir()
    for f in sorted((a.tables/'figures').iterdir()):
        if f.is_file():
            copy2(f,figures/f.name)
    exported=public_excerpts(a.tables/'concurrent_kernel_events.csv',a.publish/'concurrent_kernel_events.csv')
    copy2(a.burner,a.publish/'burner_final.json')
    source=WORK/'poc_flashvep/sd_pdv_phase12'
    archive=a.raw/'release_audit'
    archive.mkdir()
    snapshot=archive/'source'
    snapshot.mkdir()
    for path in sorted(source.iterdir()):
        if path.is_file():
            copy2(path,snapshot/path.name)
    report=WORK/'poc_flashvep/reports/sd_pdv_phase12_selective_intra_gpu_dv_overlap_summary.md'
    copy2(report,snapshot/report.name)
    with (archive/'raw_sha256.tsv').open('x',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(('path','bytes','sha256'))
        for path in core_files(a.raw,a.tables):
            writer.writerow((path.relative_to(a.raw),path.stat().st_size,digest(path)))
    write(a.publish/'artifact_manifest.json',dict(raw_root=str(a.raw),tables=str(a.tables),
          raw_checksum_ledger=str(archive/'raw_sha256.tsv'),
          raw_checksum_ledger_sha256=digest(archive/'raw_sha256.tsv'),
          full_kernel_event_sha256=digest(a.tables/'concurrent_kernel_events.csv'),
          kernel_excerpt_rows=exported,
          public_hashes={str(p.relative_to(a.publish)):digest(p) for p in sorted(a.publish.rglob('*')) if p.is_file()},
          source_hashes={p.name:digest(p) for p in sorted(snapshot.iterdir()) if p.is_file()},
          scope='No full generated token arrays or input text in the public branch.'))


if __name__ == '__main__':
    main()
