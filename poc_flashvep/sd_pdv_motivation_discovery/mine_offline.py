"""Check released MineDraft batch execution separately from the HTTP route."""

import argparse
import json
from pathlib import Path
from time import monotonic

from vllm import LLM, SamplingParams

from ..pd_prefill_acceleration_composability.pcp.run_native import save
from .config import DRAFTS, TARGET_REPO, snapshot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=8)
    a=p.parse_args()
    rows=json.loads(a.pool.read_text())["rows"][8:8+a.n]
    model=LLM(model=str(snapshot(TARGET_REPO)),dtype="bfloat16",tensor_parallel_size=2,
              enforce_eager=True,disable_async_output_proc=True,max_model_len=4608,
              max_num_batched_tokens=4608,max_num_seqs=16,gpu_memory_utilization=.65,
              num_gpu_blocks_override=2048,enable_chunked_prefill=False,
              speculative_config=dict(method="draft_model",model=str(snapshot(DRAFTS["draft_model"])),
                  draft_tensor_parallel_size=1,num_speculative_tokens=5,is_parallel=True,
                  force_pearl=False,tetris=False,disable_logprobs=True))
    start=monotonic()
    outputs=model.generate([{"prompt_token_ids":r["prompt"]} for r in rows],
                           SamplingParams(temperature=0,max_tokens=64,ignore_eos=True),use_tqdm=False)
    save(a.out,dict(evidence="CORRECTNESS_ONLY",batch_elapsed_s=monotonic()-start,
         rows=[dict(id=r["id"],status="OK" if len(o.outputs[0].token_ids)==64 else "FAILED",
                    prompt_sha256=r["prompt_sha256"], output_ids=list(o.outputs[0].token_ids))
               for r,o in zip(rows,outputs)]))


if __name__=="__main__":
    main()
