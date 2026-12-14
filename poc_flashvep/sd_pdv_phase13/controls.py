"""Run preregistered Natural EOS and short-input controls on the spare pair."""

import subprocess
import sys
from time import sleep, time

from ..sd_pdv_phase7.common import digest, read, write
from .campaign import PYTHON, RAW
from .heldout import source_identity


def main():
    selected=read(RAW/'selection_lock.json')
    if source_identity()!=selected['source_sha256']:
        raise ValueError('Keep the held-out runtime fixed for the workload control.')
    split=read(RAW/'inputs/holdout_manifest.json')
    workloads=('longbench','i1k512')
    manifests={x:RAW/'inputs'/f'{x}.phase13hold.json' for x in workloads}
    hashes={x:digest(p) for x,p in manifests.items()}
    if any(hashes[x]!=split['cohorts'][x]['sha256'] for x in workloads):
        raise ValueError('The additional held-out bank changed.')
    plans={}
    for arm,variant in (('native','native'),('sync','eagle_sync'),('prefix','eagle_native_prefix')):
        scope=f'control_held_{arm}'
        plans[scope]=[str(PYTHON),'-B','-m',__package__+'.serve','--gpus','6,7','--layouts','pd',
            '--method','eagle3','--k','5','--alpha',variant,'--workloads','longbench:1.9,i1k512:4.8',
            '--pools',str(RAW/'inputs'),'--split','phase13hold','--arrival','constant','--port','28400',
            '--context','34816','--batch','8192','--kv','24','--seed','133579','--n','384','--warm','8',
            '--observer','off','--state','--monitor-memory','--cache',str(RAW/'caches/eagle3'),
            '--out',str(RAW/'runs'/scope)]
    write(RAW/'control_lock.json',dict(epoch=time(),workloads=list(workloads),source_sha256=source_identity(),
        bank_sha256=hashes,gpus=[6,7],plans=plans,n=384,warm=8,
        evidence_scope='One start per arm. Sustained Natural EOS and a short-input screen. No capacity sweep.'))
    previous='resume_cupti_prefix'
    cutoff=read(RAW/'campaign_start.json')['cutoff_epoch']
    for scope,argv in plans.items():
        while not (RAW/'leases'/f'{previous}.json').is_file():
            if time()+840>=cutoff:
                raise TimeoutError('The spare pair did not return before the cutoff.')
            sleep(3)
        subprocess.run([sys.executable,'-B','-m',__package__+'.campaign','run','--name',scope,
                        '--gpus','6,7','--cpus','48-63','--track','online','--timeout','660','--',*argv],check=True)
        previous=scope
    while not (RAW/'leases'/f'{previous}.json').is_file():
        if time()>=cutoff:
            raise TimeoutError('The last workload control did not return.')
        sleep(3)
    print('All supplemental workload controls returned.',flush=True)


if __name__=='__main__':
    main()
