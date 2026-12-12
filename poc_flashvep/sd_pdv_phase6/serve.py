"""Attach Phase VI observers to the pinned Phase V worker plan."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as previous
from ..sd_pdv_phase5 import serve as phase5
from ..sd_pdv_phase2 import cancel
from .cohort import cancellation, cohort


EXTENDED={}
# Phase VIII can supply a dedicated peer-aware physical worker. The
# original Phase VI entry point still rejects that combination.
PEER_PHYSICAL_OBSERVER=False
for count, ratios in ((5,(1,4)),(6,(1,2,3,4,5)),(8,(1,2,3,4,5,6,7))):
    for p in ratios:
        dv=count-p
        EXTENDED[f"{p}p_{dv}dv"]=previous.Layout(("p",)*p+("d",)*dv)
for count in (6,8):
    EXTENDED[f"{count-1}pv_1d"]=previous.Layout(("agg",)*(count-1)+("draft",),
                                               shared=(tuple(range(count-1)),count-1))


def put_flag(cmd,key,value):
    if key in cmd:
        cmd[cmd.index(key)+1]=value
    else:
        cmd.extend([key,value])


def main():
    opt = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    opt.add_argument("--observer",choices=("off","host","cupti"),default="off")
    opt.add_argument("--delay-us",type=int,choices=(0,100,250,500,1000),default=0)
    chosen, args = opt.parse_known_args()
    if "--profile" in args:
        opt.error("Set --observer in place of --profile.")
    if chosen.delay_us and chosen.observer!="host":
        opt.error("The delay diagnostic requires the host observer.")
    if chosen.observer=="cupti":
        args += ["--profile","cupti"]

    parser, run_main = phase5.parse, previous.main
    state = {}
    command = sys.argv.copy()
    sources = {f.name:f.read_bytes() for f in Path(__file__).parent.glob("*.py")}

    def parse():
        a=parser()
        if (chosen.observer!="off" and a.actor_pipeline) or (
                chosen.observer=="cupti" and a.peer_control and not PEER_PHYSICAL_OBSERVER):
            opt.error("Use the synchronous retained engine paths for the observer.")
        if chosen.observer=="host":
            a.profile="host"
        state["out"]=a.out
        return a

    def instrumented_main():
        original_servers = previous.servers
        original_actor = previous.shared_actor

        def servers(a, layout, physical, port):
            plan = original_servers(a,layout,physical,port)
            for worker in plan:
                if worker.get("target_tp",1)!=1:
                    raise RuntimeError("The request observer is qualified for TP1 only.")
                cmd=worker["cmd"]
                if worker.get("draft_residency")=="one_shared_actor":
                    if a.shared_policy=="phase4":
                        raise RuntimeError("Use a Phase V Shared Drafter policy for this trace.")
                    worker_type="Peer" if worker.get("draft_control_transport")=="peer_control_ready_event" else "Shared"
                elif "draft_physical_gpu" in worker:
                    worker_type="Placed"
                else:
                    worker_type="Native"
                if chosen.delay_us and worker_type not in {"Shared","Peer"}:
                    raise RuntimeError("Delay injection requires the Shared Drafter protocol.")
                prefix=a.out/layout/f"events-{worker['gpu']}.jsonl"
                env=worker["env"]
                env.update(SD6_TRACE_PATH=str(prefix),SD6_ROLE=worker["role"],
                           SD6_PHYSICAL_GPU=str(worker["gpu"]),SD6_MODE=chosen.observer,
                           SD6_DELAY_US=str(chosen.delay_us))
                if worker.get("draft_actor_lane")==0:
                    env.update(SD6_ACTOR_LEADER="1",SD6_SWITCH=str(a.out/f"{layout}.sd6-switch"))
                put_flag(cmd,"--profiler-config",'{"profiler":"cuda"}')
                kind=worker_type+("PhysicalEvents" if chosen.observer=="cupti" else "Events")
                put_flag(cmd,"--worker-cls",__package__+".worker."+kind)
            return plan

        @contextmanager
        def actors(a,layout,port):
            topology = previous.LAYOUTS.get(layout)
            if not topology or not topology.shared:
                yield
                return
            switch = a.out/f"{layout}.sd6-switch"
            with switch.open("xb") as stream:
                stream.write(b"\x00")
            env={"SD6_ACTOR_SWITCH":str(switch),
                 "SD6_ACTOR_GPU":a.gpus[topology.shared[1]],
                 "SD6_ACTOR_PATH":str(a.out/f"{layout}.actor_events.jsonl")}
            with patch.dict(os.environ,env),original_actor(a,layout,port):
                yield

        with (patch.object(previous,"servers",servers),
              patch.object(previous,"shared_actor",actors)):
            if chosen.observer=="host":
                with (patch.object(previous.split,"cohort",cohort),
                      patch.object(cancel,"cohort",cancellation)):
                    return run_main()
            return run_main()

    def launch(cmd,**kwargs):
        target = "poc_flashvep.sd_pdv_phase5.shared_actor"
        if cmd[3]!=target:
            raise RuntimeError("Unexpected Phase V actor module.")
        cmd[3]=__package__+".actor"
        return subprocess.Popen(cmd,**kwargs)

    try:
        with (patch.object(sys,"argv",[sys.argv[0],*args]),patch.object(phase5,"parse",parse),
              patch.dict(previous.LAYOUTS,EXTENDED)):
            if chosen.observer=="off":
                phase5.main()
            else:
                with (patch.object(previous,"main",instrumented_main),
                      patch.object(phase5,"subprocess",SimpleNamespace(Popen=launch,STDOUT=subprocess.STDOUT))):
                    phase5.main()
    finally:
        if "out" in state and state["out"].is_dir():
            out=state["out"]
            copy=out/"phase6_source"
            copy.mkdir()
            for filename, content in sources.items():
                with (copy/filename).open("xb") as stream:
                    stream.write(content)
            metadata=dict(command=command,observer=chosen.observer,delay_us=chosen.delay_us,
                          source_sha256={k:sha256(v).hexdigest() for k,v in sources.items()})
            with (out/"phase6_observer.json").open("x") as stream:
                json.dump(metadata,stream,indent=2)


if __name__ == "__main__":
    main()
