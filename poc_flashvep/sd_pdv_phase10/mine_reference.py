"""Drive the pinned MineDraft V0 engine without altering its runtime."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from importlib.metadata import version
import os
from pathlib import Path
from time import time

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import build_async_engine_client_from_engine_args

from ..sd_pdv_motivation_discovery.config import DRAFTS, TARGET_REPO, snapshot
from ..sd_pdv_phase2.mine_online import run
from ..sd_pdv_phase7.common import read, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--role",choices=("mine","ar","sd"),required=True)
    p.add_argument("--tp",type=int,choices=(1,2,4),required=True)
    p.add_argument("--tetris",action="store_true")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--in-process",action="store_true")
    p.add_argument("--blocks",type=int)
    p.add_argument("--max-seqs",type=int,default=32)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--warm",type=int,default=8)
    p.add_argument("--qps",type=float,default=1.35)
    p.add_argument("--context",type=int,default=4608)
    p.add_argument("--cap",type=int,default=0)
    p.add_argument("--seed",type=int,default=762198)
    p.add_argument("--arrival",choices=("constant","poisson"),default="poisson")
    p.add_argument("--timeout",type=int,default=240)
    a=p.parse_args()
    visible=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible)!=a.tp+int(a.role=="mine"):
        p.error("MineDraft requires one additional device beyond the Target TP group.")
    spec=None if a.role=="ar" else dict(
        method="draft_model",model=str(snapshot(DRAFTS["draft_model"])),
        draft_tensor_parallel_size=1,num_speculative_tokens=5,
        is_parallel=a.role=="mine",force_pearl=False,tetris=a.tetris,
        tetris_turn_on_batch_size=1,tetris_capacity=0,tetris_extra_proposals=3,
        disable_logprobs=True)
    args=AsyncEngineArgs(model=str(snapshot(TARGET_REPO)),dtype="bfloat16",
        enforce_eager=a.eager,tensor_parallel_size=a.tp,disable_async_output_proc=True,
        max_model_len=a.context,max_num_batched_tokens=a.context,max_num_seqs=a.max_seqs,
        gpu_memory_utilization=.65,num_gpu_blocks_override=a.blocks,enable_chunked_prefill=False,
        speculative_config=spec,disable_log_requests=True)
    a.out.mkdir()
    write(a.out/"plan.json",dict(requests=vars(a)|{"out":str(a.out),"pool":str(a.pool)},
        active_gpu_count=len(visible),torch=version("torch"),vllm=version("vllm"),epoch=time(),
        speculative_config=spec,ingress="Async engine API",scope="OFFICIAL_REFERENCE"))

    async def experiment():
        async with AsyncExitStack() as stack:
            client=await stack.enter_async_context(build_async_engine_client_from_engine_args(
                args,a.in_process))
            y=await run(a,[client],read(a.pool))
            return y | {"engine_type":type(client).__name__}

    result=asyncio.run(experiment())
    write(a.out/"result.json",result)
    print(result["status"],result.get("summary"),flush=True)


if __name__=="__main__":
    main()
