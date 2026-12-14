"""Prepare development-only banks with a fixed context and output contract."""

from pathlib import Path

from ..sd_pdv_phase7.common import digest, read, write
from .campaign import PREVIOUS, RAW


def main():
    p6 = RAW.parent / 'sd-pdv-phase6-20261211' / 'length_controlled'
    p10 = RAW.parent / 'sd-pdv-phase10-20261213'
    p11 = PREVIOUS / 'inputs' / 'screen'
    bank = {
        'i1k512': (p11/'w4.screen.json', None),
        'i1k1024': (p11/'w5.screen.json', None),
        'i4k256': (p10/'new_inputs/banks/w3.confirm.json', None),
        'i8k512': (p11/'w2.screen.json', 512),
        'i16k128': (p11/'w1.screen.json', None),
        'i16k512': (p11/'w1.screen.json', 512),
        'i32k128': (p6/'i32k_o64.screen.json', 128),
        'longbench': (p11/'w6.screen.json', None),
        'mixed': (p11/'mix.screen.json', None),
    }
    metadata={}
    for label,(source,cap) in bank.items():
        value=read(source)
        rows=value['rows']
        if cap is not None:
            if any(row.get('natural') for row in rows):
                raise ValueError('Do not replace a Natural EOS contract.')
            rows=[row | {'output_tokens': cap} for row in rows]
        dest=RAW/'inputs'/f'{label}.development.json'
        write(dest,value | dict(workload=label, split='phase12_development', rows=rows),compact=True)
        metadata[label]=dict(source=str(source),source_sha256=digest(source),sha256=digest(dest),
                             available=len(rows),output_cap_override=cap,scope='development only')
    write(RAW/'inputs'/'source_manifest.json',metadata)


if __name__ == '__main__':
    main()
