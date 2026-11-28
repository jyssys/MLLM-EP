"""Run paired Qwen3 MoE Native PD, DP2, true DP2/EP2 and TP2 cohorts."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import aiohttp

from ..pd_resource_complementary_parallelism import moe_ep_native, native
from ..pd_resource_complementary_parallelism.decode_stream import CONNECTION_KEEPALIVE_S
from .backlog_dispatch import BacklogDispatch
from .idle_gate import IdleGate


MODEL_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
NIXL_OBSERVER_SHA256 = "b30e830a386e309367b97c6db8d29278c4fe50e38f3cf165996298269745e4ca"
CONNECTOR_PULL = {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
                  "remote_block_ids": None, "remote_host": None, "remote_port": None}


@dataclass(frozen=True)
class Cohort:
    label: str
    source: Path
    rows: list
    qps: float


def load_case(spec, context):
    label, source, _, qps = native.parse_case(spec)
    trace = json.loads(source.read_bytes())
    rows = trace["requests"]
    if not trace.get("nonthinking") or not rows or len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError(f"Invalid non-thinking workload: {source}")
    if (not qps > 0 or rows[0]["arrival_unit_s"] != 0
            or any(a["arrival_unit_s"] >= b["arrival_unit_s"] for a,b in zip(rows,rows[1:]))):
        raise ValueError(f"Invalid open-loop schedule: {source}")
    for row in rows:
        if row["input_tokens"] != len(row["prompt_token_ids"]) or row["output_tokens"] < 16:
            raise ValueError(f"Invalid token count: {row['request_id']}")
        if row["output_tokens"]+row["input_tokens"] > context:
            raise ValueError(f"Input and output exceed context: {row['request_id']}")
    return Cohort(label,source,rows,qps)


async def prepare_kv(session, port, row, request_id):
    body = {"model": native.MODEL, "prompt": row["prompt_token_ids"], "max_tokens": 1,
            "temperature": 0, "ignore_eos": True, "stream": False, "kv_transfer_params": CONNECTOR_PULL}
    async with session.post(native.URL(port,"v1/completions"), json=body,
                            headers={"x-request-id":request_id+":P"}) as response:
        response.raise_for_status()
        output = await response.json()
    params = output["kv_transfer_params"]
    if (not params["do_remote_prefill"] or not params["remote_block_ids"]
            or params["remote_num_tokens"] != row["input_tokens"]):
        raise ValueError("P did not produce all original request KV pages")
    return params


async def decode_kv(session, port, row, params, request_id):
    body = {"model":native.MODEL, "prompt":row["prompt_token_ids"], "max_tokens":row["output_tokens"],
            "temperature":0, "ignore_eos":True, "stream":True, "return_token_ids":True,
            "kv_transfer_params":params}
    submitted = time.monotonic()
    stamps, tokens = [], []
    async with session.post(native.URL(port,"v1/completions"),json=body,
                            headers={"x-request-id":request_id+":D"}) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            for choice in json.loads(line[5:])["choices"]:
                if values := choice.get("token_ids"):
                    tokens.extend(values)
                    stamps.extend([time.monotonic()]*len(values))
    if len(tokens) != row["output_tokens"]:
        raise ValueError("D did not finish the fixed-length decode calibration")
    itl = [(later-earlier)*1000 for earlier,later in zip(stamps,stamps[1:])]
    return {"request_id":row["request_id"], "input":row["input_tokens"], "first":stamps[0], "last":stamps[-1],
            "submitted":submitted, "output":len(tokens), "token_ids":tokens, "itl_ms":itl,
            "tpot_ms":statistics.mean(itl), "decode_slo":statistics.mean(itl)<=33 and max(itl)<=34,
            "imported_prompt_tokens":params["remote_num_tokens"]}


async def calibrate_decode(session, servers, source, output, sizes):
    ports = {role.rstrip("0"):port for role,port,_ in servers}
    measurements = []
    for size in sizes:
        if size > len(source.rows):
            raise ValueError("Insufficient distinct prepared input for D batch")
        for repeat in range(3):
            rows = source.rows[:size]
            label = f"dcal-{source.label}-{size}-{repeat}"
            ids = [f"{label}-{index}" for index in range(size)]
            params = await asyncio.gather(*(prepare_kv(session,ports["P"],row,rid)
                                            for row,rid in zip(rows,ids,strict=True)))
            before = time.monotonic()
            decoded = await asyncio.gather(*(decode_kv(session,ports["D"],row,ref,rid)
                                             for row,ref,rid in zip(rows,params,ids,strict=True)))
            measurements.append({"batch":size,"repeat":repeat,"start":before,"requests":decoded,
                                 "source_sha256":native.sha256(source.source.read_bytes()).hexdigest()})
    native.write(output,measurements)


async def worker_call(session,port,method,*args):
    async with session.post(native.URL(port,"collective_rpc"),json={"method":method,"args":args}) as response:
        response.raise_for_status()
        return await response.json()


async def run(args, servers, cases, decode_sources):
    async with AsyncExitStack() as resources, aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480),
                                    connector=aiohttp.TCPConnector(limit=0,keepalive_timeout=CONNECTION_KEEPALIVE_S),
                                    trust_env=False) as session:
        if args.decode_io_cpus:
            from ..pd_resource_complementary_parallelism.decode_stream import IsolatedDecodeClient

            args.decode_client = await resources.enter_async_context(IsolatedDecodeClient(args.decode_io_cpus))
        await asyncio.gather(*(native.ready(session,server) for server in servers))
        p = [port for label,port,_ in servers if label.startswith("P")]
        d = [port for label,port,_ in servers if not label.startswith("P")]
        counts = dict.fromkeys(p+d,0)
        prefix = cases[0].rows[:min(4,len(cases[0].rows))]
        warm = await asyncio.gather(*(native.generate(session,args,row,time.monotonic(),index,p,d,counts)
                                     for index,row in enumerate(prefix)))
        native.write(args.out/"warmup.json",warm)
        if not all(row["status"]=="OK" for row in warm):
            raise RuntimeError("Native warmup failed")
        if args.activity_library or args.cross_layer_blocks:
            layouts = {}
            for role,port,_ in servers:
                async with session.post(native.URL(port,"collective_rpc"),json={"method":"study_cache_layout"}) as response:
                    layouts[role] = {"status":response.status,"body":await response.text()}
            native.write(args.out/"kv_layout.json",layouts)
        if args.worker_extension:
            experts = {}
            for role,port,_ in servers:
                directory = (args.out/"worker_layout"/role).resolve()
                directory.mkdir(parents=True)
                await worker_call(session,port,"study_moe_layout",str(directory))
                ranks = [json.loads(path.read_bytes()) for path in sorted(directory.glob("rank-*-tp-*.json"))]
                expected = 2 if args.layout in ("ep2","tp2") else 1
                if len(ranks) != expected:
                    raise RuntimeError(f"Incomplete {role} worker layout receipt: {len(ranks)}/{expected}")
                experts[role] = {"results":ranks}
            native.write(args.out/"moe_layout.json",experts)
        global_natural = args.natural
        deflect_at = args.deflect_at
        for case in cases:
            args.deflect_at = args.route_case.get(case.label,deflect_at)
            if case.label in args.gate_case:
                backlog, limit = args.gate_case[case.label]
                args.idle_gate = IdleGate(backlog, limit, args.max_helper_tokens)
            else:
                args.idle_gate = None
            dispatch = args.dispatch_case.get(case.label)
            args.backlog_dispatch = BacklogDispatch(*dispatch,args.max_helper_tokens) if dispatch else None
            args.natural = global_natural or case.label in args.natural_case
            raw = case.label,case.source,case.rows,case.qps
            if case.label in args.profile:
                await native.cohort(session,args,servers,raw,"_clean_before")
                if args.nixl_observer_source:
                    location = str((args.out/f"{case.label}_nixl_reads.jsonl").resolve())
                    await worker_call(session,d[0],"study_nixl_begin",args.nixl_observer_source,location)
                try:
                    await native.cohort(session,args,servers,raw,"_profile",profiled=True)
                finally:
                    if args.nixl_observer_source:
                        await worker_call(session,d[0],"study_nixl_end")
                await native.cohort(session,args,servers,raw,"_clean_after")
            elif case.label in args.shape:
                await native.cohort(session,args,servers,raw,"_shape",shape_observed=True)
            else:
                await native.cohort(session,args,servers,raw)
        for case in decode_sources:
            await calibrate_decode(session,servers,case,args.out/f"{case.label}_decode_calibration.json",args.decode_sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--layout", choices=("pd","prefill","dp2","ep2","tp2"),required=True)
    parser.add_argument("--case",action="append",required=True,metavar="LABEL:PATH:QPS")
    parser.add_argument("--decode-case",action="append",default=[])
    parser.add_argument("--decode-sizes",type=int,nargs="+",default=[1,4,8,16])
    parser.add_argument("--batch-tokens",type=int,default=8192)
    parser.add_argument("--d-batch-tokens",type=int)
    parser.add_argument("--cache-gib",type=float,default=48)
    parser.add_argument("--max-seqs",type=int,default=128)
    parser.add_argument("--max-model-len",type=int,default=32768)
    parser.add_argument("--port",type=int,default=19554)
    parser.add_argument("--activity-library",type=Path)
    parser.add_argument("--profile",action="append",default=[])
    parser.add_argument("--shape",action="append",default=[])
    parser.add_argument("--deflect-at",type=int,default=0)
    parser.add_argument("--gate-case",action="append",default=[],metavar="LABEL:P_BACKLOG:NATIVE_LIMIT")
    parser.add_argument("--dispatch-case",action="append",default=[],metavar="LABEL:P_CREDITS:BACKLOG:NATIVE_LIMIT")
    parser.add_argument("--route-case",action="append",default=[],metavar="LABEL:P_BACKLOG")
    parser.add_argument("--d-scheduler-cls")
    parser.add_argument("--d-scheduler-trace")
    parser.add_argument("--d-token-clock")
    parser.add_argument("--d-engine-metrics",action="store_true")
    parser.add_argument("--p-cpus")
    parser.add_argument("--d-cpus")
    parser.add_argument("--client-cpus")
    parser.add_argument("--decode-io-cpus",help="Measure D SSE on an independent local process with these CPUs")
    parser.add_argument("--latency-only",action="store_true",help="Keep counter snapshots, skip periodic polling during traffic")
    parser.add_argument("--cross-layer-blocks",action="store_true")
    parser.add_argument("--nixl-push",action="store_true")
    parser.add_argument("--block-size",type=int,choices=(16,32,64),default=16)
    parser.add_argument("--max-helper-tokens",type=int,default=16384)
    parser.add_argument("--prefix-fraction",type=float,help="P fraction for the static Generic Token Split")
    parser.add_argument("--natural",action="store_true")
    parser.add_argument("--natural-case",action="append",default=[])
    parser.add_argument("--all2all-backend",choices=moe_ep_native.ALL2ALL_BACKENDS,default="allgather_reducescatter")
    parser.add_argument("--profile-prefill-only",action="store_true")
    parser.add_argument("--layout-audit",action="store_true",help="Read resident EP mapping and workspace outside the ROI")
    parser.add_argument("--nixl-observer-source",type=str,help="Pinned prior pure-Python NIXL READ observer")
    args = parser.parse_args()
    model = Path(args.model).resolve(strict=True)
    args.model = str(model)
    rev = model/".cache/huggingface/download/config.json.metadata"
    if rev.read_text().splitlines()[0] != MODEL_REVISION:
        parser.error("Model does not match the pinned revision")
    cases = [load_case(spec,args.max_model_len) for spec in args.case]
    decode = [load_case(spec,args.max_model_len) for spec in args.decode_case]
    labels = {case.label for case in cases}
    if len(labels) != len(cases):
        parser.error("Cohort labels must be unique")
    gate_cases = {}
    for specification in args.gate_case:
        try:
            label,backlog,limit = specification.split(":")
            backlog,limit = int(backlog),int(limit)
        except ValueError:
            parser.error("Invalid exclusive D gate")
        if label not in labels or label in gate_cases or min(backlog,limit)<0:
            parser.error("Use one gate with nonnegative limits per listed cohort")
        gate_cases[label] = backlog,limit
    if gate_cases and (args.layout!="pd" or args.prefix_fraction is not None or args.deflect_at or args.profile):
        parser.error("Test the exclusive D gate separately from ordinary deflection, token split and profiling")
    args.gate_case = gate_cases
    route_cases = {}
    for specification in args.route_case:
        try:
            label,backlog = specification.split(":")
            backlog = int(backlog)
        except ValueError:
            parser.error("Invalid D-local request routing")
        if label not in labels or label in route_cases or label in gate_cases or backlog<1:
            parser.error("Use one route with a positive P backlog for an eligible cohort")
        route_cases[label] = backlog
    if (route_cases or args.d_scheduler_cls) and (args.layout!="pd" or args.prefix_fraction is not None):
        parser.error("Test the D scheduler and whole routing in the full-PD configuration")
    if args.d_scheduler_trace and (not args.d_scheduler_cls or not Path(args.d_scheduler_trace).is_absolute()):
        parser.error("Provide a custom D scheduler and an absolute file for diagnostic scheduler tracing")
    if args.d_token_clock and (not args.d_scheduler_cls or not Path(args.d_token_clock).is_absolute()):
        parser.error("Provide a custom scheduler and an absolute file for the diagnostic token clock")
    if args.d_engine_metrics and args.layout!="pd":
        parser.error("Engine metrics collection is a D-only option")
    if args.decode_io_cpus and (args.layout!="pd" or args.profile or args.decode_case):
        parser.error("Use the isolated D HTTP reader for full PD serving comparisons")
    args.route_case = route_cases
    dispatch_cases = {}
    for specification in args.dispatch_case:
        try:
            label,credits,backlog,limit = specification.split(":")
            credits,backlog,limit = int(credits),int(backlog),int(limit)
        except ValueError:
            parser.error("Invalid P FIFO dispatch configuration")
        if (label not in labels or label in dispatch_cases or label in gate_cases or label in route_cases
                or credits<1 or min(backlog,limit)<0):
            parser.error("Use one FIFO dispatch with positive P credits and nonnegative limits per cohort")
        dispatch_cases[label] = credits,backlog,limit
    if dispatch_cases and (args.layout!="pd" or args.deflect_at or args.prefix_fraction is not None or args.profile):
        parser.error("Test FIFO dispatch independently of token split, global deflection and profiling")
    args.dispatch_case = dispatch_cases
    if (set(args.profile)|set(args.shape)|set(args.natural_case))-labels:
        parser.error("Observed and Natural EOS labels must name requested cases")
    if (args.profile or args.shape) and (args.layout != "pd" or not args.activity_library
                                        or not args.activity_library.is_file()):
        parser.error("Native CUPTI and scheduler observation require PD plus the collector")
    if len(args.profile)>1:
        parser.error("The CUPTI collector supports one active interval per worker restart")
    if args.nixl_observer_source and (not args.profile or not Path(args.nixl_observer_source).is_file()):
        parser.error("A pinned NIXL source and paired profile cohort are required")
    if args.nixl_observer_source:
        pinned = Path(args.nixl_observer_source).resolve()
        if native.sha256(pinned.read_bytes()).hexdigest() != NIXL_OBSERVER_SHA256:
            parser.error("NIXL observer does not match the published prior source")
        args.nixl_observer_source = str(pinned)
    if (args.deflect_at or args.decode_case or args.prefix_fraction is not None) and args.layout != "pd":
        parser.error("Deflection and prepared decode require PD")
    if args.prefix_fraction is not None and (not 0<args.prefix_fraction<1 or args.deflect_at):
        parser.error("Use a positive partial prefix fraction with its own comparison arm")
    if (args.cross_layer_blocks or args.block_size!=16) and (args.layout!="pd" or args.prefix_fraction is not None):
        parser.error("Transport layout experiments use the full PD handoff")
    if args.nixl_push and (args.layout!="pd" or args.prefix_fraction is not None or args.decode_case or args.nixl_observer_source):
        parser.error("NIXL Push requires paired whole-request PD and excludes READ-only diagnostics")
    expected = 1 if args.layout=="prefill" else 2
    if len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != expected:
        parser.error("The lease must exactly match the worker placement")
    args.mode = args.layout if args.layout in ("pd","prefill") else "dp"
    args.attention,args.p_tp,args.apc,args.no_chunk = "FLASH_ATTN",1,False,False
    args.profile_case,args.shape_case = None,None
    args.force_hnd,args.enforce_eager = args.cross_layer_blocks,False
    args.decode_all2all_backend,args.decode_batch_tokens = None,None
    args.prefix_connector_module = f"{__package__}.token_connector" if args.prefix_fraction is not None else None
    extension = args.layout_audit or args.nixl_observer_source or args.cross_layer_blocks
    args.worker_extension = f"{__package__}.layout_worker.LayoutWorker" if extension else None
    groups = []
    for text in (args.p_cpus,args.d_cpus,args.client_cpus,args.decode_io_cpus):
        if text:
            try:
                cpus = {int(cpu) for cpu in text.split(",")}
            except ValueError:
                parser.error("Provide CPU affinity as comma-separated CPU IDs")
            if not cpus<=os.sched_getaffinity(0) or any(cpus&group for group in groups):
                parser.error("Affinity needs authorized CPUs disjoint across P, D and client")
            groups.append(cpus)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.d_engine_metrics:
        from .engine_metrics import prepare_stat_logger_overlay

        args.d_engine_overlay = str(prepare_stat_logger_overlay(args.out/".engine-stats-plugin"))
    source_files = [Path(__file__),Path(native.__file__),Path(native.__file__).with_name("decode_stream.py")]
    for name in ("backlog_dispatch.py","idle_gate.py","decode_priority_scheduler.py","engine_metrics.py"):
        path = Path(__file__).with_name(name)
        if path.is_file():
            source_files.append(path)
    native.write(args.out/"study_config.json",{**vars(args),"model_revision":MODEL_REVISION,
                                               "slo":native.SLO,"source_revision":MODEL_REVISION,
                                               "slo_units":"milliseconds"} | {
            "experiment_source_sha256":{path.name:native.sha256(path.read_bytes()).hexdigest() for path in source_files},
            "client_connection_keepalive_s":CONNECTION_KEEPALIVE_S,
            "out":str(args.out),"activity_library":str(args.activity_library),
            "nixl_observer_sha256":native.sha256(Path(args.nixl_observer_source).read_bytes()).hexdigest()
            if args.nixl_observer_source else None})
    placements = {"pd": (("P",0,1),("D",1,1)),"prefill":(("PREF",0,1),),
                  "dp2":(("R",0,1),("R",1,1)),"tp2":(("R",0,2),),"ep2":()}
    servers = []
    configured = args.batch_tokens
    try:
        if args.layout=="ep2":
            servers.append(moe_ep_native.launch(args,"R",0,args.port))
        for index,(role,start,ntp) in enumerate(placements[args.layout]):
            args.batch_tokens = (args.d_batch_tokens or configured) if role=="D" else configured
            member = index if role=="R" else 0
            servers.append(native.launch(args,role,member,start,ntp,args.port+index))
        args.batch_tokens = configured
        if args.client_cpus:
            os.sched_setaffinity(0,{int(cpu) for cpu in args.client_cpus.split(",")})
        asyncio.run(run(args,servers,cases,decode))
    finally:
        for _,_,process in servers:
            if process.poll() is None:
                process.terminate()
        for _,_,process in servers:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
