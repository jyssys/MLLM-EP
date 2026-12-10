"""Reuse the pinned Phase IV online harness for new worker configurations."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as previous
from . import native_tp


PIPELINE = {"pipe2_fixed":"fixed","pipe2_windowed":"windowed",
            "pipe2_balanced":"balanced"}
ADDED = {
    "4pv_1d":previous.Layout(("agg","agg","agg","agg","draft"),shared=((0,1,2,3),4)),
    "2p_3dv":previous.Layout(("p","p","d","d","d")),
    "3p_2dv":previous.Layout(("p","p","p","d","d")),
    "pv_tp2_d":previous.Layout(("agg","rank","draft"),shared=((0,),2)),
    "pv_tp4_d":previous.Layout(("agg","rank","rank","rank","draft"),shared=((0,),4)),
}
TP_REMOTE = {"pv_tp2_d":2, "pv_tp4_d":4}


def wait_for_tp_release(devices, check, timeout=20):
    """Wait for already-terminating TP children to release the lease."""
    deadline = monotonic()+timeout
    while True:
        try:
            check(devices)
            return
        except RuntimeError as exc:
            if "Leased GPU already in use" not in str(exc) or monotonic() >= deadline:
                raise
        sleep(.25)


def drop_prefill_spec_metrics(plan):
    cmd=plan["cmd"]
    flag="--per-request-spec-decode-metrics"
    if plan["role"]=="p" and "--speculative-config" not in cmd and flag in cmd:
        i=cmd.index(flag)
        del cmd[i:i+2]


def parse():
    # Do not consume Phase IV's --n as an abbreviation of --native-nccl-only.
    own = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    own.add_argument("--layouts", required=True)
    own.add_argument("--draft-tp", choices=("default", "one", "match"), default="default")
    own.add_argument("--shared-policy",choices=("phase4","fifo","opportunistic","bounded","adaptive"),
                     default="phase4")
    own.add_argument("--shared-single-view",action="store_true")
    own.add_argument("--shared-telemetry",action="store_true")
    own.add_argument("--peer-control",action="store_true")
    own.add_argument("--actor-pipeline",choices=("fixed","ready","balanced"))
    own.add_argument("--actor-wakeup",action="store_true")
    own.add_argument("--actor-cpu-reply",action="store_true")
    own.add_argument("--prefill-batch",type=int,choices=(2048,4096,8192,16384))
    own.add_argument("--prefill-no-draft",action="store_true")
    own.add_argument("--pending-batches",type=int,choices=(1,2))
    own.add_argument("--native-nccl-only",action="store_true")
    x, rest = own.parse_known_args()
    layouts = x.layouts.split(",")
    translated = ",".join("agg" if layout in native_tp.NATIVE_TP else PIPELINE.get(layout,layout)
                          for layout in dict.fromkeys(layouts))
    with patch.object(sys, "argv", [sys.argv[0], *rest, "--layouts", translated]):
        a = previous.parse()
    a.draft_tp = x.draft_tp
    a.shared_policy = x.shared_policy
    a.shared_single_view = x.shared_single_view
    a.shared_telemetry = x.shared_telemetry
    a.peer_control = x.peer_control
    a.actor_pipeline = x.actor_pipeline
    a.actor_wakeup = x.actor_wakeup
    a.actor_cpu_reply = x.actor_cpu_reply
    a.prefill_batch = x.prefill_batch
    a.native_nccl_only = x.native_nccl_only
    if a.native_nccl_only and not a.correctness_only:
        own.error("The forced collective control is a correctness diagnostic.")
    if x.pending_batches is not None:
        if not set(layouts) <= set(PIPELINE)|{"fixed","dynamic"}:
            own.error("The pending batch control applies to the in-process pipeline.")
        a.pending=x.pending_batches
    if x.prefill_no_draft:
        a.producer_spec = False
    a.layouts = layouts
    if (a.actor_wakeup or a.actor_cpu_reply) and not a.actor_pipeline:
        own.error("Stage-ready wakeup and host-only replies require an external Draft pipeline.")
    if (a.peer_control and (a.shared_policy=="phase4" or a.shared_transport!="mapped_host"
                            or a.shared_control!="packed")):
        own.error("Peer control needs the Phase V actor with mapped_host and packed settings.")
    if len(set(layouts)) != len(layouts):
        own.error("Select each layout once.")
    for layout in layouts:
        external_profile=(a.actor_pipeline and a.profile=="cupti" and a.shared_policy!="phase4")
        if (a.actor_pipeline and layout in previous.LAYOUTS and
                previous.LAYOUTS[layout].shared and a.profile!="none" and not external_profile):
            own.error("External Draft tracing needs CUPTI and the separate actor control channel.")
        if layout in TP_REMOTE and ((a.profile!="none" and not external_profile) or a.apc or a.method=="ar"
                                    or len(a.gpus)!=TP_REMOTE[layout]+1):
            own.error("Use one Native Target TP group plus one external Draft and APC off.")
        if layout in PIPELINE and (len(a.gpus)!=2 or a.profile=="nsys"
                                   or a.transport!="ring"):
            own.error("The two-batch port uses two GPUs, a packed ring, and CUPTI or no collector.")
        if layout not in native_tp.NATIVE_TP:
            continue
        try:
            native_tp.topology(layout, a.gpus)
        except ValueError as exc:
            own.error(str(exc))
        if a.profile != "none":
            own.error("The Phase IV CUDA collector does not distinguish Native TP ranks.")
    return a


def run():
    if "--help" in sys.argv and "--layouts" not in sys.argv:
        print("Phase V layouts: " + ", ".join(native_tp.NATIVE_TP)
              + ". --draft-tp selects default, one, or match.")
        previous.parse()
    a = parse()
    original = previous.servers
    original_actor = previous.shared_actor
    physical_available = previous.native.available
    stop = previous.native.stop
    tp_devices = []
    external_tp = False
    sources = {f.name:f.read_bytes() for f in Path(__file__).parent.glob("*.py")}

    def external_pipeline(plan,a):
        for child in plan:
            if child.get("draft_residency")!="one_shared_actor":
                continue
            if a.peer_control:
                child["env"]["SD5_PEER_CONTROL"]="1"
                child["draft_control_transport"]="peer_control_ready_event"
                if not a.actor_pipeline and child.get("target_tp",1)==1:
                    native_tp.replace_flag(child["cmd"],"--worker-cls",
                                           __package__+".peer_control.Worker")
            if not a.actor_pipeline:
                continue
            lane=child["draft_actor_lane"]
            child["env"].update(SD5_DV_POLICY=a.actor_pipeline,
                                SD5_DV_READY_SOCKET=a.actor_socket+f".r{lane}",
                                SD5_ACTOR_WAKEUP=str(int(a.actor_wakeup)),
                                SD5_ACTOR_CPU_REPLY=str(int(a.actor_cpu_reply)))
            cmd=child["cmd"]
            worker="ProfiledWorker" if a.profile=="cupti" else "Worker"
            if child.get("target_physical_gpus"):
                child["env"]["SD5_TP_DEVICE_IDS"]=",".join(map(str,child["target_physical_gpus"]))
            native_tp.replace_flag(cmd,"--worker-cls",__package__+".actor_pipeline."+worker)
            native_tp.replace_flag(cmd,"--scheduler-cls",__package__+".actor_pipeline.Scheduler")
            cmd[cmd.index("--async-scheduling")]="--no-async-scheduling"
            child["execution_mode"]="two bounded batches with asynchronous external Draft replies"
        return plan

    def tune_prefill(plan,a):
        for child in plan:
            if not a.producer_spec:
                drop_prefill_spec_metrics(child)
            if a.native_nccl_only and child.get("target_tp",1)>1:
                child["cmd"].append("--disable-custom-all-reduce")
                child["env"].update(NCCL_ALGO="Ring",NCCL_PROTO="Simple")
                child["collective_control"]="native NCCL ring and simple protocol"
            if child["role"]=="p" and a.prefill_batch is not None:
                native_tp.replace_flag(child["cmd"],"--max-num-batched-tokens",a.prefill_batch)
                child["prefill_role_batch_tokens"] = a.prefill_batch
        return plan

    def servers(a, layout, physical, port):
        nonlocal external_tp
        tp_devices.clear()
        external_tp = layout in TP_REMOTE
        if layout in native_tp.NATIVE_TP:
            plan = native_tp.servers(a, layout, physical, port, previous.worker)
            tp_devices.extend(str(gpu) for child in plan for gpu in child["target_physical_gpus"])
            return tune_prefill(plan,a)
        if layout in TP_REMOTE:
            group, draft = a.gpus[:-1],a.gpus[-1]
            plan = native_tp.target_group(
                previous.worker(a,physical,group[0],"agg",port),group,physical,"default")
            native_tp.put_flag(plan["cmd"],"--worker-cls",__package__+".tp_proxy.Worker")
            plan["cmd"].extend(["--async-scheduling","--scheduler-cls",
                                "poc_flashvep.sd_pdv_phase4.shared_draft.GreedyScheduler"])
            plan["env"].update(SD4_SHARED_LANE="0",SD4_SHARED_SOCKET=a.actor_socket,
                               SD4_SHARED_TRANSPORT=a.shared_transport,
                               SD4_SHARED_CONTROL=a.shared_control)
            plan.update(draft_physical_gpu=int(draft),draft_uuid=physical[draft],
                        draft_residency="one_shared_actor",draft_actor_pid=a.actor_pid,
                        draft_actor_lane=0,draft_transport=a.shared_transport,
                        execution_mode="synchronous TP rank-zero Draft and token broadcast")
            tp_devices.extend(group)
            return tune_prefill(external_pipeline([plan],a),a)
        if layout in PIPELINE:
            plan = original(a, PIPELINE[layout], physical, port)
            for child in plan:
                worker = "ProfiledWorker" if a.profile=="cupti" else "Worker"
                native_tp.replace_flag(child["cmd"],"--worker-cls",
                                       __package__ + ".pipeline." + worker)
                child["execution_mode"] = "two-batch packed-input threaded Native proposer"
            return plan
        return tune_prefill(external_pipeline(original(a, layout, physical, port),a),a)

    def drain(children):
        stop(children)
        if tp_devices and not external_tp:
            wait_for_tp_release(tp_devices,physical_available)

    @contextmanager
    def shared_actor(a,layout,port):
        # The actor opens peer CUDA contexts on Target GPUs. Wait for those
        # GPUs only after the actor, not just the HTTP workers, has exited.
        try:
            with actor_context(a,layout,port):
                yield
        finally:
            if layout in TP_REMOTE and tp_devices:
                wait_for_tp_release(a.gpus,physical_available)

    @contextmanager
    def actor_context(a,layout,port):
        if a.shared_policy=="phase4":
            with original_actor(a,layout,port):
                yield
            return

        def launch(cmd,**kwargs):
            expected = "poc_flashvep.sd_pdv_phase4.shared_draft"
            if cmd[3] != expected:
                raise RuntimeError("Unexpected shared-Draft launch command.")
            cmd[3] = __package__ + ".shared_actor"
            cmd.extend(["--policy",a.shared_policy])
            if a.shared_single_view:
                cmd.append("--single-view")
            if a.shared_telemetry:
                cmd.extend(["--telemetry",str(a.out/f"{layout}.draft_batches.jsonl")])
            return subprocess.Popen(cmd,**kwargs)

        # Change only the Phase IV actor process. Preserve its credential,
        # wait-for-ready, exact telemetry and cleanup logic.
        adapter = SimpleNamespace(Popen=launch,STDOUT=subprocess.STDOUT)
        with patch.object(previous,"subprocess",adapter), original_actor(a,layout,port):
            yield

    try:
        with (patch.object(previous, "parse", lambda:a),
              patch.object(previous, "servers", servers),
              patch.object(previous, "shared_actor", shared_actor),
              patch.object(previous.native, "stop", drain)):
            previous.main()
    finally:
        if a.out.is_dir():
            folder = a.out/"phase5_source"
            folder.mkdir()
            for name, content in sorted(sources.items()):
                with (folder/name).open("xb") as f:
                    f.write(content)
            previous.native.save(a.out/"phase5_source_sha256.json",
                                 {k:hashlib.sha256(v).hexdigest() for k,v in sources.items()})


def main():
    with (patch.dict(previous.LAYOUTS,ADDED),
          patch.object(previous,"TWO_GPU",previous.TWO_GPU|set(PIPELINE.values()))):
        run()


if __name__ == "__main__":
    main()
