"""Run a small same-TP AR reference and retained-architecture check."""

import argparse
import os
import subprocess
import sys

from .campaign import PHASE12, RAW


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',required=True)
    p.add_argument('--port',type=int,required=True)
    a=p.parse_args()
    commands=[('ar','0','agg','poc_flashvep.sd_pdv_phase5.serve'),
              ('eagle3','5','pv_d',__package__+'.serve'),
              ('dflash','15','pv_d',__package__+'.serve')]
    failures=0
    for i,(method,k,layout,module) in enumerate(commands):
        env=os.environ|dict(PVD_EMBED_ATTEST_TRACE='0',SD4_REMOTE_DRAFT_UNCOMPILED='1' if method=='eagle3' else '')
        cmd=[sys.executable,'-B','-m',module,'--gpus',a.gpus,'--layouts',layout,
             '--method',method,'--k',k,'--workloads','i1k512:2,longbench:0.85',
             '--pools',str(PHASE12/'inputs'),'--split','development','--port',str(a.port+40*i),
             '--n','8','--warm','4','--context','34816','--batch','8192','--kv','24',
             '--batch-invariant','--correctness-only','--cap','64','--arrival','constant',
             '--seed','175489','--cache',str(RAW/'caches'/method),
             '--out',str(RAW/'runs'/f'exact_{method}')]
        print('CORRECTNESS ARM',method,flush=True)
        failures+=subprocess.run(cmd,env=env,check=False).returncode!=0
    raise SystemExit(int(failures!=0))


if __name__=='__main__':
    main()
