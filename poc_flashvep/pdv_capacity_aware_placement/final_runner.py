"""Run an independent replay, seal the choices, and queue the native held-out starts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep, time

from . import optimizer, protocol
from .plans import PAIRS


def affinity(gpus):
    g=set(gpus)
    if g<={0,1}:
        return "0-43"
    if g<={2,3}:
        return "48-91"
    if g<={0,1,2,3}:
        return "0-91"
    if g<={4,5}:
        return "96-139"
    if g<={6,7}:
        return "144-187"
    if g<={4,5,6,7}:
        return "96-187"
    return "0-187" if 6 in g and 7 in g else "0-92,96-139"


def args(a,cell,name,suite,previous,seal=None):
    pair=cell["workload"]["pair"]
    m=PAIRS[pair]
    mapping=a.snapshots
    gpus=cell["gpus"]
    cli=[sys.executable,"-B","-m",__package__+".launch_frozen","--name",name,
         "--pair",pair,"--suite",str(suite),"--root",str(a.root),"--shared-base",str(a.shared_base),
         "--native-python",str(a.native_python),"--model",str(mapping[m.generator]),
         "--verifier-model",str(mapping[m.verifier]),"--gpus",",".join(map(str,gpus)),
         "--affinity",affinity(gpus),"--wait",str(a.gpu_wait)]
    for p in previous:
        cli.extend(("--after",p))
    if seal:
        cli.extend(("--seal",str(seal)))
    return cli


def read_identity(a,cell_path):
    cell=json.loads(cell_path.read_text())
    protocol.validate(cell)
    man=a.root/"workloads"/(cell["manifest"]+".json")
    warm=a.root/"workloads"/(cell.get("warm_manifest","cap_warm")+".json")
    # Only freeze filenames, hashes and request counts here. The prediction
    # does not receive the reserved answers or their future generation.
    inputs=dict(cell=optimizer.sha(cell_path),bundle=optimizer.sha(a.bundle),
                manifest=optimizer.sha(man),warm=optimizer.sha(warm))
    return cell,inputs


def call(command,log):
    with log.open("xb") as f:
        p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"Command exited {p.returncode}. See {log}.")


def poll(path,deadline):
    while monotonic()<deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        sleep(3)
    raise TimeoutError(f"No reservation receipt within the registered waiting period: {path}.")


def process(a,bundle,cell_path,previous,scheduled):
    cell,ids=read_identity(a,cell_path)
    name=cell["name"]
    dest=a.root/"freeze"/name
    dest.mkdir(parents=True,exist_ok=False)
    optimizer.save(dest/"cell.json",cell)
    stage=None
    rows=[]
    previous_jobs=list(previous)
    if a.replay:
        stage=protocol.replay(bundle,cell)
        stage["input_sha256"]={k:ids[k] for k in ("bundle","cell")}
        ids["replay_manifest"]=stage["replay_manifest_sha256"]=optimizer.sha(a.root/"workloads"/"cap_replay.json")
        optimizer.save(dest/"replay_receipt.json",stage)
        if stage["replay_keys"]:
            p=dest/"replay_suite.json"
            optimizer.save(p,stage["suite"]["cases"])
            n=name+"_replay"
            call(args(a,cell,n,p,previous_jobs),dest/"replay_launch.log")
            scheduled.append(n)
            r=poll(a.root/"leases"/(n+".json"),monotonic()+a.gpu_wait+a.replay_wait)
            optimizer.save(dest/"replay_lease.json",r)
            metrics_dir=dest/"short_measurements"
            if (a.root/n).exists():
                command=[str(a.native_python),"-B","-m",__package__+".measure","--root",str(a.root),
                         "--include",n,"--out",str(metrics_dir),"--workers","2"]
                call(command,dest/"replay_collect.log")
                rows=optimizer.read_training([metrics_dir/"runs.json"],matched_short_replay=True)
                ids["replay_metrics"]=optimizer.sha(metrics_dir/"runs.json")
            previous_jobs=[n]
    receipt=protocol.seal(bundle,cell,stage,rows)
    receipt["input_sha256"]=ids
    receipt["code_sha256"]={n:optimizer.sha(Path(__file__).with_name(n)) for n in (
        "protocol.py","optimizer.py","cost.py","capacity.py","baselines.py","demand.py","placement.py","online.py","suite.py","tp_suite.py",
        "launch_frozen.py")}
    loc=dest/"frozen_receipt.json"
    optimizer.save(loc,receipt)
    launched=[]
    for name,x in receipt["native_starts"].items():
        p=dest/(name+".json")
        optimizer.save(p,x["cases"])
        call(args(a,cell,name,p,previous_jobs,loc),dest/(name+"_launch.log"))
        scheduled.append(name)
        previous_jobs=[name]
        launched.append(name)
    return dict(cell=cell["name"],launched=launched,decision_sha256=optimizer.sha(loc),
                selected=receipt["proposed_zero_replay"],selected_replay=receipt["proposed_with_replay"],
                last_job=previous_jobs[0],finished_queue_epoch=time())


def chain(a,bundle,paths):
    before=a.after
    out=[]
    failed=[]
    for path in paths:
        scheduled=[]
        try:
            d=process(a,bundle,path,before,scheduled)
        except (OSError,ValueError,RuntimeError,TimeoutError) as e:
            failure=dict(cell_file=str(path),error=str(e),queued=scheduled)
            failed.append(failure)
            print(json.dumps(failure),flush=True)
            if scheduled:
                before=[scheduled[-1]]
            continue
        before=[d["last_job"]]
        out.append(d)
        print(json.dumps(d),flush=True)
    return out,failed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell",type=Path,action="append",required=True)
    for k in ("bundle","root","shared-base","native-python","snapshot-map","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--replay",action="store_true")
    p.add_argument("--gpu-wait",type=int,default=25800)
    p.add_argument("--replay-wait",type=int,default=10800)
    a=p.parse_args()
    a.snapshots=json.loads(a.snapshot_map.read_text())
    bundle=json.loads(a.bundle.read_text())
    groups={}
    for path in a.cell:
        cell=json.loads(path.read_text())
        key=tuple(cell["gpus"])
        if any(g!=key and set(g)&set(key) for g in groups):
            p.error("Run overlapping physical GPU scopes in a separate ordered stage.")
        groups.setdefault(key,[]).append(path)
    finished=[]
    failed=[]
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        submitted={pool.submit(chain,a,bundle,paths):gpus for gpus,paths in groups.items()}
        for f in as_completed(submitted):
            try:
                successes,failures=f.result()
                finished.extend(successes)
                failed.extend(dict(gpus=submitted[f],**row) for row in failures)
            except (OSError,ValueError,RuntimeError,TimeoutError) as e:
                failed.append(dict(gpus=submitted[f],error=str(e)))
    optimizer.save(a.out,dict(launches=finished,errors=failed,ended_epoch=time()))
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
