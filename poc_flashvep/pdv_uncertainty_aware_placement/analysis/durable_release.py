"""Collect previously registered Native experiments independent of terminal sessions."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import sleep, time


PKG = "poc_flashvep.pdv_uncertainty_aware_placement"
MEASURE = "poc_flashvep.pdv_capacity_aware_placement.measure"
ORIGINAL = {
    "core2b_omni": ("core2b_after_motivation1", "core2b_controls", "core2b_scout", "core2b_incumbent"),
    "core3a_q4p1": ("core3a_wait2",),
    "core4a_q4p65": ("core4a_wait2", "core4a_incumbent_wait2"),
    "mixed3a_q3p85": ("mixed3a_wait2", "mixed3a_controls_wait2"),
    "scale6a_q5p75": ("scale6a",),
    "scale8a_q7p25": ("scale8a",),
}
# Leave room for every registered start, drain, and closeout.
MARGIN = {"core2b_omni":7800, "core3a_q4p1":6100, "core4a_q4p65":7200,
          "mixed3a_q3p85":3100, "scale6a_q5p75":3800, "scale8a_q7p25":4400,
          "hidden_matched_q3p05":3750}


def read(path):
    return json.loads(path.read_text())


def run(module,args,*,analysis=False):
    cmd=[sys.executable,"-B","-m",module,*map(str,args)]
    subprocess.run((["nice","-n","8"] if analysis else [])+cmd,check=True)


class Campaign:
    def __init__(self,args):
        self.root=args.root
        self.design=args.root/"design"
        self.cutoff=read(args.root/"environment.json")["cutoff_epoch"]
        self.base=args.base
        self.python=args.native_python
        self.frames=read(Path(__file__).resolve().parents[1]/"final_frames.json")
        self.hidden=read(self.design/"hidden_matched_native_reg_v1.json")
        self.studies={tag:tuple(self.design/(k+".study.json") for k in keys)
                      for tag,keys in ORIGINAL.items()}
        for value in args.renewed_study:
            tag,path=value.split("=",1)
            src=Path(path).resolve()
            if tag not in args.only or src.parent!=self.design.resolve():
                raise ValueError("Use a renewed study in an explicitly selected original family.")
            revised=read(src)
            old=revised.pop("renewed_from")
            original=Path(old["path"]).resolve()
            if (original not in [p.resolve() for p in self.studies[tag]] or
                    sha256(original.read_bytes()).hexdigest()!=old["sha256"]):
                raise ValueError("The renewed guard must preserve the registered study.")
            basic=read(original)
            basic.pop("renewed_from",None)
            profiles,registered=revised.pop("profiles"),basic.pop("profiles")
            if revised!=basic or profiles.keys()!=registered.keys():
                raise ValueError("The renewal changed a frozen setting.")
            for key,item in profiles.items():
                before=registered[key]
                if item==before:
                    continue
                eq=lambda d:{k:v for k,v in d.items() if k not in ("job","source_job")}
                if (item.get("source_job")!=before["job"] or
                        not item["job"].startswith(before["job"]+"_") or eq(item)!=eq(before)):
                    raise ValueError("Only the recorded job name may change.")
            self.studies[tag]=tuple(src if p.resolve()==original else p for p in self.studies[tag])
        self.legacy={}
        for s in args.legacy:
            tag,pid=s.split("=")
            p=Path("/proc")/pid
            self.legacy[tag]=p

    def ready(self,names):
        return all((self.root/"leases"/(name+".json")).is_file() for name in names)

    def started(self,name):
        return any(x.exists() for x in (self.root/name,self.root/"jobs"/name,
                                         self.root/"leases"/(name+".json")))

    def prior_active(self,tag):
        p=self.legacy.get(tag)
        try:
            return p is not None and tag.encode() in (p/"cmdline").read_bytes()
        except (FileNotFoundError,ProcessLookupError):
            return False

    def launch(self,name,*,pair,gpus,cpu,lock,previous=None,wait):
        higher=["--after",previous] if previous else []
        run(PKG+".launch",["--root",self.root,"--base",self.base,"--native-python",self.python,
            "--suite",self.design/(name+".json"),"--name",name,"--pair",pair,
            "--gpus",gpus,"--affinity",cpu,"--wait",wait,"--final-lock",lock,*higher])

    def collect(self,name,out,lock=None):
        result=out/"runs.json"
        if not result.is_file():
            run(MEASURE,["--root",self.root,"--out",out,"--include",name,"--workers",3],
                analysis=True)
        if lock and not (out/"heldout.json").is_file():
            run(PKG+".evaluate",["--locked",lock,"--runs",result,"--out",out/"heldout.json"],
                analysis=True)

    def frame(self,tag):
        f=self.frames[tag]
        base=f"{f['pair']}_final_{tag}"
        lock=self.design/(base+".lock.json")
        names=[base+f"_s{i+1}" for i in range(f["starts"])]
        out=self.root/"review"/(tag+"_heldout")
        if (out/"heldout.json").is_file():
            return "COLLECTED"
        if self.prior_active(tag):
            return None
        if self.ready(names):
            if not lock.is_file():
                raise ValueError(f"Final lease without the locked decision: {tag}.")
            self.collect(base+"_s*",out,lock)
            return "COLLECTED"
        if all(self.started(k) for k in names):
            return None
        wait=min(12600,int(self.cutoff-time()-MARGIN[tag]))
        if wait <= 0:
            return "DO_NOT_START_NEAR_CUTOFF"
        specs=self.studies[tag]
        profiles=[item["job"] for p in specs for item in read(p)["profiles"].values()]
        if not self.ready(profiles):
            return None
        missing=[k for k in profiles if not (self.root/k/"choice.json").is_file()]
        if missing:
            raise ValueError(f"Unmeasured registered profiles: {missing}.")
        if not lock.is_file():
            run(PKG+".confirm_study",["--root",self.root,"--study",specs[0],"--name",tag,
                "--port",f["port"],"--starts",f["starts"],"--split","final","--seed",f["seed"],
                "--final-warm",f["warm"],*[v for s in specs[1:] for v in ("--supplement",s)]])
        for i,name in enumerate(names):
            if not self.started(name):
                self.launch(name,pair=f["pair"],gpus=f["gpus"],cpu=f["cpu"],lock=lock,
                            previous=names[i-1] if i else None,wait=wait)
        return None

    def axis(self):
        name="m1_dev_hidden_capacity_axes"
        if not self.ready([name]):
            return None
        out=self.root/"review"/"hidden_capacity_axes"
        self.collect(name,out)
        p=out/"release_analysis"
        if not (p/"hidden_axes_demand.json").is_file():
            run(PKG+".analysis.hidden_axes_eval",["--root",self.root,"--receipt",
                self.design/(name+".control.json"),"--index",out/"runs.json","--out",p],
                analysis=True)
        return "COLLECTED"

    def hidden_final(self):
        tag="hidden_matched_q3p05"
        base="m1_confirm_hidden_matched"
        lock=self.design/(base+".lock.json")
        names=[base+f"_s{i+1}" for i in range(self.hidden["confirmed_starts"])]
        out=self.root/"review"/"hidden_matched_heldout"
        if (out/"heldout.json").is_file():
            return "COLLECTED"
        if self.ready(names):
            if not lock.is_file():
                raise ValueError("Found an unsealed Hidden Demand result.")
            self.collect(base+"_s*",out,lock)
            return "COLLECTED"
        if all(self.started(k) for k in names):
            return None
        wait=min(7200,int(self.cutoff-time()-MARGIN[tag]))
        if wait <= 0:
            return "DO_NOT_START_NEAR_CUTOFF"
        if not self.ready([x["name"] for x in self.hidden["profile"].values()]):
            return None
        if not lock.is_file():
            run(PKG+".analysis.seal_hidden_confirm",["--root",self.root,
                "--study",self.design/"hidden_matched_native_reg_v1.json",
                "--prior",self.design/"m1_final_core2a_q3p05.choices.json"])
        if self.hidden["requested_gpus"]!=[6,7]:
            raise ValueError("Do not extend the disjoint GPU contract.")
        for i,name in enumerate(names):
            if not self.started(name):
                self.launch(name,pair="m1",gpus="6,7",cpu="144-191",lock=lock,
                            previous=names[i-1] if i else None,wait=wait)
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","native-python"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--legacy",action="append",default=[])
    parser.add_argument("--only",action="append",choices=sorted(ORIGINAL),default=[],
                        help="Collect selected original families after an audited wait renewal.")
    parser.add_argument("--renewed-study",action="append",default=[],
                        help="Family=path from the wait-only renewal receipt.")
    a=parser.parse_args()
    c=Campaign(a)
    waiting={k:(lambda tag=k:c.frame(tag)) for k in (a.only or ORIGINAL)}
    if not a.only:
        waiting.update(hidden_axes=c.axis,hidden_matched_q3p05=c.hidden_final)
    suffix="."+".".join(sorted(set(a.only))) if a.only else ""
    with (a.root/("durable_release"+suffix+".lock")).open("a") as scope:
        fcntl.flock(scope,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while waiting and time()<c.cutoff and not (a.root/"restore_ready.json").is_file():
            for name,operation in list(waiting.items()):
                try:
                    status=operation()
                except Exception as err:
                    status=f"REVIEW_REQUIRED: {err!r}"
                if status is not None:
                    print(json.dumps(dict(epoch=time(),frame=name,status=status)),flush=True)
                    del waiting[name]
            if waiting:
                sleep(min(20,max(0,c.cutoff-time())))
    print(json.dumps(dict(epoch=time(),pending=sorted(waiting))),flush=True)


if __name__=="__main__":
    main()
