"""Instrument the retained Graph PV/D plan. Do not change placement."""

from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as launch
from ..sd_pdv_phase5 import serve as retained
from ..sd_pdv_phase7.common import write


def main():
    args=sys.argv[1:]
    def value(flag, default=None):
        return args[args.index(flag)+1] if flag in args else default

    if value('--layouts')!='pv_d' or value('--batch','8192')!='8192' or '--apc' in args:
        raise ValueError('Audit only the existing two-device Graph PV/D with APC off and budget 8192.')
    if value('--profile','none')!='none' or value('--graph','FULL_AND_PIECEWISE')=='NONE':
        raise ValueError('Use the native graph plan. The auditor owns its diagnostic profile window.')
    if value('--peer-transport','packed')!='packed':
        raise ValueError('Preserve the packed peer-buffer transport.')
    out=Path(value('--out'))
    sources={p.name:p.read_bytes() for p in Path(__file__).parent.glob('*.py')}
    original=launch.servers

    def servers(cfg, layout, physical, port):
        plan=original(cfg,layout,physical,port)
        if len(plan)!=1 or layout!='pv_d' or 'draft_physical_gpu' not in plan[0]:
            raise RuntimeError('Unexpected Graph PV/D placement.')
        worker=plan[0]
        cmd=worker['cmd']
        index=cmd.index('--worker-cls')+1
        variants={'poc_flashvep.sd_pdv_phase2.placement.Worker':'AuditPlaced',
                  'poc_flashvep.sd_pdv_phase4.placed.Worker':'AuditGraphFallback'}
        chosen=variants.get(cmd[index])
        if chosen is None:
            raise RuntimeError(f'Do not replace an unaudited worker: {cmd[index]}')
        worker['poc_original_worker']=cmd[index]
        worker['env'].update(PVD_EMBED_AUDIT_DIR=str(out/layout),
                             PVD_EMBED_PV_GPU=str(worker['gpu']),
                             PVD_EMBED_DRAFT_GPU=str(worker['draft_physical_gpu']),
                             PVD_EMBED_METHOD=cfg.method,
                             PVD_EMBED_ATTEST_TRACE=os.environ.get('PVD_EMBED_ATTEST_TRACE','1'))
        cmd[index]=__package__+'.worker.'+chosen
        return plan

    try:
        with patch.object(launch,'servers',servers):
            retained.main()
    finally:
        if out.is_dir():
            source=out/'embedding_poc_source'
            source.mkdir()
            for name,content in sources.items():
                with (source/name).open('xb') as f:
                    f.write(content)
            write(out/'embedding_poc_invocation.json',dict(argv=sys.argv,
                  source_sha256={k:sha256(v).hexdigest() for k,v in sources.items()}))


if __name__=='__main__':
    main()
