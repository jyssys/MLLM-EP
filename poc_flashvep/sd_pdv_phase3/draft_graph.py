"""Opt-in CUDA Graph for the Native Independent Draft decode tail."""

from dataclasses import replace
from functools import wraps
import logging
import os

import torch
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator
from vllm.v1.worker.gpu_worker import Worker as NativeWorker

LOG = logging.getLogger(__name__)


def install(drafter):
    if not isinstance(drafter, StandaloneARSpeculator) or drafter.dcp_size != 1:
        raise ValueError("Draft decode graph requires Native TP1 Independent Draft")
    eligible = {int(n) for n in os.environ.get("SD3_DRAFT_GRAPH_SHAPES", "1,2,4,8,16").split(",")}
    graphs = {}
    warm_counts = {}
    stats = [0,0]
    native = drafter._multi_step_decode

    @wraps(native)
    def graph_decode(batch, num_rejected, num_reqs, skip_attn, num_tokens_across_dp):
        if (skip_attn or num_tokens_across_dp is not None or num_reqs not in eligible
                or drafter.num_speculative_steps < 2 or torch.cuda.is_current_stream_capturing()):
            return native(batch,num_rejected,num_reqs,skip_attn,num_tokens_across_dp)
        warm = all("-warm-" in rid for rid in batch.req_ids)
        if num_reqs not in graphs:
            if not warm or warm_counts.get(num_reqs,0) < 2:
                if warm:
                    warm_counts[num_reqs] = warm_counts.get(num_reqs,0) + 1
                stats[1] += not warm
                return native(batch,num_rejected,num_reqs,skip_attn,num_tokens_across_dp)
            # Graph inputs have stable device addresses. The GPU still uses
            # the exact live sequence lengths and the Native cache block table.
            lengths = torch.empty_like(batch.seq_lens[:num_reqs])
            indices = torch.empty_like(batch.idx_mapping[:num_reqs])
            rejected = torch.empty_like(num_rejected[:num_reqs])
            upper = torch.full((num_reqs,),drafter.max_model_len,
                               device="cpu",dtype=torch.int32)
            fixed = replace(batch,seq_lens=lengths,idx_mapping=indices,
                            seq_lens_cpu_upper_bound=upper)
            lengths.copy_(batch.seq_lens[:num_reqs])
            indices.copy_(batch.idx_mapping[:num_reqs])
            rejected.copy_(num_rejected[:num_reqs])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                native(fixed,rejected,num_reqs,False,None)
            graphs[num_reqs] = (graph,lengths,indices,rejected)
            LOG.warning("SD3 Draft decode graph captured batch=%d steps=%d",
                        num_reqs,drafter.num_speculative_steps-1)
        else:
            graph,lengths,indices,rejected = graphs[num_reqs]
            lengths.copy_(batch.seq_lens[:num_reqs])
            indices.copy_(batch.idx_mapping[:num_reqs])
            rejected.copy_(num_rejected[:num_reqs])
        graph.replay()
        stats[0] += not warm
        if not warm and (sum(stats) in (1,64) or sum(stats)%512==0):
            LOG.warning("SD3 Draft decode measured hits=%d misses=%d shapes=%s",
                        *stats,sorted(graphs))

    drafter._multi_step_decode = graph_decode


class Worker(NativeWorker):
    def _make_model_runner(self):
        runner = super()._make_model_runner()
        install(runner.speculator)
        return runner
