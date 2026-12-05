"""Verify fresh token generation from all authorized burner sessions."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep, time


PATTERN=re.compile(r"\[GPU (\d+)\] rounds=(\d+) generated_tokens=(\d+)")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a new restoration receipt.")
    sys.path.insert(0,str(a.base.resolve()))
    from poc_flashvep.mllm_epd_prefill_heavy_token_split.common import resources
    owner=resources()
    gpu_ids=set(range(8))
    burners=owner.burners()
    if set(burners)!=gpu_ids:
        raise RuntimeError(f"Missing an approved burner device: {sorted(gpu_ids-burners.keys())}")
    logs={k:(Path("/proc")/str(pid)/"fd/1").resolve() for k,pid in burners.items()}
    if not set(logs.values())<=owner.APPROVED_LOGS:
        raise RuntimeError("Unapproved burner log owner.")
    offsets={p:p.stat().st_size for p in logs.values()}
    initial=monotonic()
    epoch=time()
    while monotonic()-initial<a.timeout:
        if owner.burners()!=burners:
            raise RuntimeError("The authorized burner session set changed during validation.")
        lines={}
        for path,start in offsets.items():
            with path.open("rb") as f:
                f.seek(start)
                for line in f.read().decode(errors="replace").splitlines():
                    match=PATTERN.search(line)
                    if match:
                        gpu,rounds,tokens=map(int,match.groups())
                        if logs.get(gpu)==path and rounds>0 and tokens>0:
                            lines[gpu]=dict(rounds=rounds,generated_tokens=tokens)
        apps=owner.processes()
        if gpu_ids==set(lines)=={r["gpu"] for r in apps}:
            if not all(os.getsid(r["pid"])==burners[r["gpu"]] and
                       (Path("/proc")/str(r["pid"])).stat().st_uid==os.getuid() for r in apps):
                raise RuntimeError("GPU process ownership does not match approved sessions.")
            rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu",
                                          "--format=csv,noheader"],text=True).splitlines()
            report=dict(scope="VERIFIED_APPROVED_BURNERS",verified_epoch=time(),fresh_log_observation_since=epoch,
                        gpu_ids=sorted(gpu_ids),approved_burner_sessions=burners,compute_apps=apps,
                        fresh_token_progress=lines,nvidia_smi_snapshot=rows)
            with a.out.open("x") as f:
                json.dump(report,f,indent=2)
            print(json.dumps(report),flush=True)
            return
        sleep(4)
    raise TimeoutError("Not all eight devices recorded a fresh generation round.")


if __name__=="__main__":
    main()
