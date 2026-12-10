"""Explicit TP groups. Each independent replica owns one disjoint group."""

from importlib.metadata import version
import json
from pathlib import Path


NATIVE_TP = {
    "agg_tp2": ("agg", 2),
    "agg_tp4": ("agg", 4),
    "agg_tp8": ("agg", 8),
    "pd_tp2": ("pd", (2,2)),
    "pd_p_tp2": ("pd", (2,1)),
    "pd_dv_tp2": ("pd", (1,2)),
}


def topology(layout, gpus):
    family, tp = NATIVE_TP[layout]
    if len(set(gpus)) != len(gpus):
        raise ValueError("The physical GPUs must form disjoint, complete TP groups.")
    if family == "pd":
        p_tp,dv_tp=tp
        if len(gpus)!=p_tp+dv_tp:
            raise ValueError("Use one complete TP group per Native P/DV stage.")
        return [("p",tuple(gpus[:p_tp])),("d",tuple(gpus[p_tp:]))]
    if len(gpus)%tp:
        raise ValueError("The physical GPUs must form complete TP groups.")
    return [("agg",tuple(gpus[i:i+tp])) for i in range(0,len(gpus),tp)]


def replace_flag(command, flag, value):
    if command.count(flag)!=1:
        raise ValueError("Expected exactly one value for "+flag)
    command[command.index(flag)+1] = str(value)


def put_flag(command,flag,value):
    if flag in command:
        replace_flag(command,flag,value)
    else:
        command.extend([flag,str(value)])


def target_group(server, group, physical, draft_tp):
    tp = len(group)
    uuids = [physical[gpu] for gpu in group]
    command = server["cmd"]
    replace_flag(command, "--tensor-parallel-size", tp)
    if tp > 1:
        command.extend(["--distributed-executor-backend", "mp"])
    if "--speculative-config" in command and draft_tp != "default":
        cfg = json.loads(command[command.index("--speculative-config")+1])
        cfg["draft_tensor_parallel_size"] = 1 if draft_tp == "one" else tp
        replace_flag(command, "--speculative-config", json.dumps(cfg))
    cache = Path(server["env"]["VLLM_CACHE_ROOT"])/(
        "tp" + str(tp) + "-g" + "-".join(group) + "-draft-" + draft_tp)
    server["env"].update(CUDA_VISIBLE_DEVICES=",".join(uuids),
                         VLLM_CACHE_ROOT=str(cache))
    server.update(target_tp=tp, target_physical_gpus=[int(x) for x in group],
                  target_uuids=uuids, draft_tp_request=draft_tp,
                  runtime_version=version("vllm"))
    return server


def servers(a, layout, physical, port, build_tp1):
    output=[target_group(build_tp1(a,physical,group[0],role,port+i),
                          group,physical,a.draft_tp)
            for i,(role,group) in enumerate(topology(layout,a.gpus))]
    for server in output:
        server["cmd"].extend(["--worker-cls",__package__+".weight_audit.Worker"])
    return output
