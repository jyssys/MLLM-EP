"""Retain the approved burner guard and record new burner state outside Git."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep, time

from ..pdv_dense_motivation import gpu_scope
from ..sd_pdv_phase7.common import write
from .campaign import BASE, RAW


def scoped_owner(root):
    sys.path.insert(0,str(BASE))
    import poc_flashvep
    base_package=str(BASE/'poc_flashvep')
    if base_package not in poc_flashvep.__path__:
        poc_flashvep.__path__.insert(0,base_package)
    from poc_flashvep.mllm_epd_prefill_heavy_token_split import common

    make=common.resources

    def resources():
        owner=make()
        owner.ROOT=root/'burner'
        owner.APPROVED_LOGS.add(owner.ROOT/'burner.log')
        (owner.ROOT/'state').mkdir(parents=True,exist_ok=True)
        return owner

    common.resources=resources
    return resources()


def increments(owner):
    info={}
    logs={}
    pattern=re.compile(rb'^\[GPU ([0-7])\] rounds=(\d+) generated_tokens=(\d+) ')
    restart=re.compile(rb'^\[GPU ([0-7])\] generation started')
    found=owner.burners()
    for gpu,pid in found.items():
        if os.getsid(pid)!=pid:
            continue
        path=(Path('/proc')/str(pid)/'fd/1').resolve(strict=True)
        if path not in owner.APPROVED_LOGS:
            raise ValueError('Burner log is not approved.')
        if path not in logs:
            with path.open('rb') as f:
                end=f.seek(0,2)
                f.seek(max(0,end-2**20))
                lines=f.read().splitlines()
            values={}
            for line in lines:
                if m:=restart.match(line):
                    values.pop(int(m[1]),None)
                if m:=pattern.match(line):
                    g,r,t=map(int,m.groups())
                    values[g]=dict(rounds=r, generated_tokens=t)
            logs[path]=values
        if gpu in logs[path]:
            info[gpu]=logs[path][gpu]|dict(pid=pid,log=str(path))
    compute=owner.processes()
    active={r['gpu'] for r in compute
            if (Path('/proc')/str(r['pid'])).exists() and os.getsid(r['pid'])==found.get(r['gpu'])}
    return {k:v for k,v in info.items() if k in active},compute


def confirm(root, out, names):
    """Require positive post-observation token deltas in the same sessions."""
    owner=scoped_owner(root)
    owner.restore(names)
    deadline=monotonic()+160
    baseline={}
    began=time()
    while monotonic()<deadline:
        fresh, compute=increments(owner)
        for gpu,x in fresh.items():
            if gpu in names and (gpu not in baseline or baseline[gpu]['pid']!=x['pid'] or
               x['rounds']<baseline[gpu]['rounds'] or x['generated_tokens']<baseline[gpu]['generated_tokens']):
                baseline[gpu]=x
        if set(baseline)==set(names) and all(g in fresh and fresh[g]['pid']==baseline[g]['pid']
                   and fresh[g]['rounds']>baseline[g]['rounds']
                   and fresh[g]['generated_tokens']>baseline[g]['generated_tokens'] for g in names):
            write(out,dict(gpu_ids=names,verified_epoch=time(),observation_started_epoch=began,
                           before=baseline,after={g:fresh[g] for g in names},compute_apps=compute,
                           fresh_token_progress={g:dict(rounds=fresh[g]['rounds']-baseline[g]['rounds'],
                               generated_tokens=fresh[g]['generated_tokens']-baseline[g]['generated_tokens'])
                               for g in names},script='/home/esjung/vllm-ep/run_utilize.sh'))
            return
        sleep(3)
    raise TimeoutError(f'Missing new burner rounds: {names}, first={baseline}, latest={fresh}')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='verify':
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('--root',type=Path,default=RAW)
        p.add_argument('--out',type=Path,required=True)
        p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
        a=p.parse_args(sys.argv[2:])
        names=list(map(int,a.gpus.split(',')))
        if len(names)!=len(set(names)) or not set(names)<=set(range(8)):
            p.error('Select distinct authorized GPUs only.')
        confirm(a.root,a.out,names)
    else:
        scoped_owner(Path(os.environ['SD12_RAW_ROOT']))
        raise SystemExit(gpu_scope.main())


if __name__ == '__main__':
    main()
