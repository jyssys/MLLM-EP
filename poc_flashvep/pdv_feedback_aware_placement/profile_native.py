"""Bracket a native live-search kernel capture with two clean runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep, time
from urllib.request import Request, urlopen

from ..pd_tts_salience_workload_reduction.serve import write
from ..pd_verification_disaggregation.capture import rollup


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("root","model","prm","manifest","warm"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--role",choices=("p","d","v"),required=True)
    p.add_argument("--layout",default="p,d,v")
    p.add_argument("--verifier",choices=("prm","think"),default="prm")
    p.add_argument("--algorithm",choices=("beam","bon"),default="beam")
    p.add_argument("--v-context",type=int,default=4096)
    p.add_argument("--v-max-tokens",type=int,default=1536)
    p.add_argument("--count",type=int,default=16)
    p.add_argument("--qps",type=float,default=1.5)
    p.add_argument("--request-timeout",type=float,default=180.)
    p.add_argument("--gen-eager",action="store_true",
                   help="Profile a matched eager Native control, not the graph-enabled deployment.")
    p.add_argument("--preflight-count",type=int,default=0,
                   help="Warm the full Native path with a separate cohort before clean1.")
    p.add_argument("--semantic-steps",action="store_true")
    a=p.parse_args()
    if a.preflight_count<0 or a.preflight_count>len(json.loads(a.warm.read_text())["rows"]):
        p.error("Preflight count must fit the separate warm-up manifest.")
    if a.preflight_count and a.warm.resolve()==a.manifest.resolve():
        p.error("Use a separate manifest for preflight and measurement.")
    a.root.mkdir(parents=True,exist_ok=False)
    ready=a.root/"server/ready.json"
    common=[sys.executable,"-B","-m"]
    launch=[*common,__package__+".launch","--out",str(ready.parent),"--gpus",a.gpus,"--layout",a.layout,
            "--model",str(a.model),"--prm",str(a.prm),"--port",str(a.port),"--profile-role",a.role,"--v-apc",
            "--verifier",a.verifier,"--v-context",str(a.v_context),*(["--gen-eager"] if a.gen_eager else [])]
    with (a.root/"controller.log").open("xb") as f:
        owner=subprocess.Popen(launch,stdout=f,stderr=subprocess.STDOUT)
    commands=dict(launch=launch,started_epoch=time(),runs={})
    try:
        deadline=monotonic()+450
        while not ready.is_file():
            if owner.poll() is not None or monotonic()>deadline:
                raise RuntimeError("Native capture workers did not start.")
            sleep(.5)
        lane=next(x for x in json.loads(ready.read_text())["lanes"] if x["role"]==a.role)
        def rpc(name):
            with urlopen(Request(lane["url"]+"/"+name,data=b"",method="POST"),timeout=55) as response:
                response.read()
            return time()-monotonic()
        def client(part, manifest, count, seed):
            return [*common,__package__+".run","--ready",str(ready),"--model",str(a.model),"--prm",str(a.prm),
                    "--manifest",str(manifest),"--warm-manifest",str(a.warm),
                    "--warm","0" if part=="preflight" else "2","--algorithm",a.algorithm,
                    "--verifier",a.verifier,"--v-context",str(a.v_context),"--v-max-tokens",str(a.v_max_tokens),
                    "--count",str(count),"--qps",str(a.qps),"--arrival-seed",str(seed),
                    "--request-timeout",str(a.request_timeout),
                    "--sticky","--out",str(a.root/(part+".json.gz")),
                    *(["--semantic-steps"] if a.semantic_steps else [])]
        if a.preflight_count:
            cmd=client("preflight",a.warm,a.preflight_count,902167)
            commands["runs"]["preflight"]=cmd
            with (a.root/"preflight.log").open("xb") as f:
                subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
        for part in ("clean1","profile","clean2"):
            cmd=client(part,a.manifest,a.count,902168)
            commands["runs"][part]=cmd
            if part=="profile":
                offset=rpc("start_profile")
            try:
                with (a.root/(part+".log")).open("xb") as f:
                    subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
            finally:
                if part=="profile":
                    rpc("stop_profile")
        if a.role=="p" and a.verifier=="prm" and not a.preflight_count:
            # The capture has ended. Verify that an append policy actually
            # dispatches before interpreting any online difference.
            for part,extras in (("append_control",[]),("append_route",["--append-local","--append-max-active","16"])):
                extra=[*common,__package__+".run","--ready",str(ready),"--model",str(a.model),"--prm",str(a.prm),
                       "--manifest",str(a.manifest),"--warm-manifest",str(a.warm),"--warm","2","--algorithm","beam",
                       "--count","32","--qps",".65","--sticky","--out",str(a.root/(part+".json.gz")),*extras]
                commands["runs"][part]=extra
                with (a.root/(part+".log")).open("xb") as f:
                    result=subprocess.run(extra,stdout=f,stderr=subprocess.STDOUT)
                commands[part+"_exit"]=result.returncode
    finally:
        if owner.poll() is None:
            owner.terminate()
        commands.update(ended_epoch=time(), exit_code=owner.wait(timeout=60))
        write(a.root/"commands.json",commands)
    db=a.root/"capture.sqlite"
    rep,=ready.parent.glob("*.nsys-rep")
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(rep)],check=True)
    rollup(db,a.root,a.role,offset)


if __name__=="__main__":
    main()
