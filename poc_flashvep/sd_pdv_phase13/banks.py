"""Build prefix-sharing probes without publishing prompts or token arrays."""

import argparse
from pathlib import Path

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from ..sd_pdv_phase7.common import digest, origin, read, stable_rank, write
from .campaign import PREVIOUS, RAW


def prefix_bank(src, out):
    source = read(src)
    rows = []
    for i, row in enumerate(source['rows'][:100]):
        prefix = source['rows'][(i % 2) * 2]['prompt'][:7168]
        prompt = prefix + row['prompt'][-1024:]
        if len(prompt) != 8192:
            raise ValueError('The bank requires fixed 8K token prompts.')
        rows.append(row | dict(prompt=prompt, id=f'xiii-prefix-{i:04d}',
                   output_tokens=64, natural=False, shared_prefix_tokens=len(prefix),
                   shared_prefix_class=i % 2,
                   prompt_sha256=prompt_hash(prompt)))
    write(out, source | dict(rows=rows, split='shared', workload='i8k512',
                              parent_hash=digest(src), synthetic_prefix=True), compact=True)


def heldout():
    development = {}
    for path in sorted((PREVIOUS/'inputs').glob('*.development.json')):
        for row in read(path)['rows']:
            development[origin(row)] = (row.get('document_group'), prompt_hash(row['prompt']))
    groups = {g for g, _ in development.values() if g}
    hashes = {h for _, h in development.values()}
    source = RAW.parent/'sd-pdv-phase11-20261214'/'inputs/confirm'
    receipt = {}
    for label, old, cap in (('i1k512','w4',None), ('i8k512','w2',512), ('i16k128','w1',None),
                            ('longbench','w6',None)):
        path = source/f'{old}.confirm.json'
        manifest = read(path)
        pool = {}
        for row in manifest['rows']:
            key = origin(row)
            if (key not in development and row.get('document_group') not in groups
                    and prompt_hash(row['prompt']) not in hashes):
                pool[key] = row
        choices = sorted(pool.values(), key=lambda r: stable_rank(134675,origin(r)))
        if len(choices) < 28:
            raise ValueError(f'Insufficient separate documents for {label}.')
        if cap is not None and any(row.get('natural') for row in choices):
            raise ValueError('Do not change a Natural EOS cap.')
        warm, measured = choices[:8], choices[8:]
        chosen = warm + [measured[i % len(measured)] for i in range(1024)]
        rows = [row | dict(id=f'xiii-hold-{label}-{i:04d}', source=origin(row),
                 output_tokens=row['output_tokens'] if cap is None else cap) for i,row in enumerate(chosen)]
        dest = RAW/'inputs'/f'{label}.phase13hold.json'
        write(dest,manifest | dict(rows=rows,split='phase13hold',workload=label),compact=True)
        receipt[label] = dict(rows=len(rows),warm_offset=len(warm),documents=len(choices),
                              measured_documents=len(measured),sha256=digest(dest),
                              origin_sha256=digest(path),origin_path=str(path))
    write(RAW/'inputs/holdout_manifest.json',dict(cohorts=receipt,
          development_docs=len(development),seed=134675,no_development_overlap=True,
          method='Reject reused original IDs, document groups, and prompt hashes. '
                 'Phase XI confirm stimuli only. Do not import prior outcomes.'))


def correctness():
    inputs = PREVIOUS/'inputs'
    wanted = ('i1k512','i8k512','i32k128','longbench')
    rows = []
    for label in wanted:
        src = read(inputs/f'{label}.development.json')
        by_doc = {origin(r):r for r in reversed(src['rows'])}
        selected = list(by_doc.values())[:12]
        if len(selected)!=12:
            raise ValueError('Use 12 source documents per correctness class.')
        rows.extend(r | dict(id=f'xiii-exact-{label}-{i}', output_tokens=r['output_tokens'] if r.get('natural') else 64)
                    for i,r in enumerate(selected))
    # Sixteen warm/control plus 32 test requests, with long and natural rows included.
    starts = [r for i in range(12) for r in rows[i::12]]
    write(RAW/'inputs/mixed.exact.json',dict(dataset='LongBench retained input-only banks',
          tokenizer='Qwen/Qwen3-8B',split='exact',workload='mixed',rows=starts),compact=True)


def geometry():
    native=read(PREVIOUS/'inputs/i8k512.development.json')
    rows=[]
    for i,r in enumerate(native['rows'][:80]):
        tokens=r['prompt'][:8192-(i%16)]
        rows.append(r | dict(id=f'xiii-page-{i:04d}', prompt=tokens,output_tokens=64,
                   natural=False,prompt_sha256=prompt_hash(tokens)))
    write(RAW/'inputs/i8k512.geometry.json',native | dict(rows=rows,split='geometry'),compact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, default=PREVIOUS / 'inputs/i8k512.development.json')
    p.add_argument('--out', type=Path, default=RAW / 'inputs/i8k512.shared.json')
    p.add_argument('--heldout', action='store_true')
    p.add_argument('--correctness', action='store_true')
    p.add_argument('--geometry', action='store_true')
    a = p.parse_args()
    if a.heldout:
        heldout()
    elif a.correctness:
        correctness()
    elif a.geometry:
        geometry()
    else:
        prefix_bank(a.src, a.out)


if __name__ == '__main__':
    main()
