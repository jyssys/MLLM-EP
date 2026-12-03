# Track C: prefill context parallelism and physical PD

The same DeepSeek-V2-Lite-Chat checkpoint and four H100 GPUs are used for all comparisons. A0 uses four independent replicas. A1 uses two PCP2 replicas. P0 uses two P replicas and two D replicas. P1 uses one PCP2 P worker with two D replicas. P_TP2 replaces PCP2 with TP2 on P. All D workers use PCP1 and DCP1. The common-policy launcher fixes BF16, chunked prefill, disabled automatic prefix caching, 8,192 batched tokens, 128 sequence slots, and 12 GiB of KV rank memory. The two replicas in P0 have separate logical KV pools. Two PCP ranks share the logical request set with replicated storage. Equal physical memory budgets do not therefore imply equal logical KV capacity.

Source audit: [vLLM 0.32.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.32.0) is the pinned package source. The local v0.26 source does not implement native NIXL PCP. In v0.32, [NIXL accepts PCP only on the producer and does not accept bidirectional transfer with PCP](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py). The [pull worker](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py) exports replicated PCP KV from rank zero. The [model runner](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/pcp_manager.py) supports dense MLA PCP with DCP1 but not with DCP>1. These source facts do not establish GPU startup, output parity, or physical transfer timings.

The Workload manifests in `workloads/` contain no source text or token arrays. They identify the exact source rows, frozen schedule, token hashes, and SHA256 of the full manifest. Recreate the full manifests with the shared `freeze_workload.py` module. The screening traces use fixed output of 16 tokens and LongBench text excerpts. They are not a natural-quality benchmark.

Runtime wheel: `vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`, SHA256 `9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b`. Checkpoint revision: [`85864749cd611b4353ce1decdb286193298f64c7`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/tree/85864749cd611b4353ce1decdb286193298f64c7). All four local safetensor shard hashes match the pinned revision's LFS object hashes. The tokenizer metadata warns above 16,384 tokens. The model config has a YaRN position limit of 163,840. The longer screen uses a 16,384-token prompt plus 16 generated tokens, as a mechanism test, not a quality claim beyond the tokenizer advisory.

Reproduction example after installing the official wheel with `torch==2.13.0+cu129`, `torchvision==0.28.0+cu129`, and `nixl==1.4.1`, and after confirming the GPU lease. The `nixl` facade selects `nixl-cu12==1.4.1` for this runtime. Installing only the CUDA backend wheel does not expose the `nixl._api` import that vLLM requires.

Use PyTorch's official [`torchcodec==0.15.0+cu129` wheel](https://download.pytorch.org/whl/cu129/torchcodec/) for this release. The default PyPI `torchcodec==1.0.0` build expected `libnvrtc.so.13` at CLI import. The pinned CUDA 12 wheel resolved that environment error. `pip check`, CUDA-masked `vllm serve --help=all`, and the native NIXL imports passed. These are CPU checks, not serving results.

The first P1 startup failed on both PCP ranks. The error was `is_padding size mismatch, expected: 16384`. This occurred in the dummy forward, before the first request or NIXL transfer. The [MoE runner](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L824-L828) gathers row tensors across PCP ranks before routing. The [v0.32 router](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L19-L23) uses the local padding mask without checking whether it covers the gathered tensor. The `--moe-compute-padding` launcher flag sets the official `VLLM_MOE_SKIP_PADDING=0` option. It disables the padding work optimization without editing the model, attention, connector, or kernels. Benchmarks with that flag are common-policy tests only when all compared arms use it.

The padding workaround alone did not make the stock P1 producer reusable. Its cache grew from 27.7% to 55.4%, 88.0%, and 99.9% as it completed successive traces. The next trace completed 1 of 32 measured requests. The other 31 timed out while P reported zero running requests and 31 waiting. These results are in `evidence/P1_pad0_start1/`. Do not use the successful request's latency to characterize the failed trace.

The v0.32 [pull worker](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L81-L87) does not send KV from nonzero PCP ranks in this layout. The [connector](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L249-L260) suppresses those ranks' completion records. The [aggregator](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/kv_transfer/kv_connector/utils.py#L63-L98) nevertheless starts with one required completion per worker when the connector does not give a count. The stock scheduler frees KV blocks after the aggregator reports completion. With PCP2, one completion was expected from each of two workers although only rank zero could report it.

`--ack-control` loads the scoped subclass in `nixl_ack_control.py` for the P worker only. It tells the native aggregator to expect one completion for this exact PCP2/TP1/PP1/DP1/DCP1 layout. It does not change the worker completion source, lease expiration, data transport, KV layout, or allocator. `--ack-audit` also checks that the scheduler does not assign a block to a different request before it sees the matching completion. Audit runs are correctness-only when evaluating performance.

The analogous rank suppression and fallback count are present in the [v0.34.0 connector](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py) and its [aggregator](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/utils.py). This is a source audit only. We did not run v0.34.0 on this host. Its official release did not provide a CUDA 12 GPU wheel, and the installed driver was 570.211.01. The local fix is a runtime integration result, not a new parallelism method.

```bash
python -m poc_flashvep.pd_prefill_acceleration_composability.freeze_workload \
  --model-id deepseek-ai/DeepSeek-V2-Lite-Chat \
  --model-revision 85864749cd611b4353ce1decdb286193298f64c7 \
  --model-path "$pcp_model_path" --archive "$pcp_longbench_zip" \
  --input 4096 --output-tokens 16 --count 8 --replicas 4 --rate 1 \
  --output /tmp/pcp-n8-4k.json
python poc_flashvep/pd_prefill_acceleration_composability/pcp/run_native.py \
  --arm P1 --moe-compute-padding --ack-control --gpus 4,5,6,7 --model "$pcp_model_path" \
  --manifest /tmp/pcp-n8-4k.json --output "$pcp_evidence_dir/P1"
```

The launcher refuses GPUs that report a compute process or more than 128 MiB memory use. It terminates only its own server process groups. It records the GPU UUID, server roles, environment, invocation, stdout/stderr, HTTP request traces, and connector metrics. `compare.py` rejects mismatched prompt hashes or arrival offsets and checks every output token. Report HTTP envelopes and NIXL aggregates separately. Neither gives GPU-exclusive compute or transfer time.

Remove only `--ack-control` to reproduce the stock completion-count problem after the padding workaround. Remove `--moe-compute-padding` to reproduce the startup failure. Use the pressure trace for the completion-count test. `verify_holds.py evidence/P1_ack_audit2/p0.log` independently checks the hold ledger. The `test_ack_control` module tests the count and block checks on CPU in the pinned environment.

## Result: runtime fix validated; online quality and performance HOLD

The scoped ACK correction restored cache reuse. In [the second GPU audit](evidence/P1_ack_audit2/p0.log), 48 requests acquired and released 39,936 logical blocks in total. The producer never had more than 4,096 blocks pending. Each release matched its hold. No pending block was reassigned to another request and no holds remained. The 32 measured requests of the 16K case generated 524,288 prompt tokens. That exceeds the producer's 414,240-token pool. The [transfer counters](evidence/P1_ack_audit2/online1.json) report zero failed transfers, lease expirations, and notifications after expiration. Timings from the audited runs are not used below.

[The CSV](screen_metrics.csv) contains every measured screening cell, including the incomplete stock P1 cell. [The figure](screen_figure.pdf) uses the common-policy A0, A1, P0, and corrected P1 starts only. These use the same 8,192/128 scheduler limits, 12 GiB KV rank budget, BF16, positive delivery-gap definition, and padding policy. They used NV18-connected H100 GPUs 4–7 and CPU affinity 96–191. The common-policy P1 has the documented ACK correction. The other arms use native vLLM. All version and manifest hashes are in the per-start plans. There is one independent start per plotted point, no confidence interval, and no strong performance claim.

| 16,384 input / 16 output | Realized req/s | A0 TTFT p95 | A1 TTFT p95 | P0 TTFT p95 | Corrected P1 TTFT p95 |
|---|---:|---:|---:|---:|---:|
| N8, nominal 0.5 | 0.740 | 292.01 ms | 231.40 ms | 495.27 ms | 448.66 ms |
| N32, nominal 2 | 1.607 | 291.28 ms | 239.84 ms | 497.19 ms | 529.70 ms |
| N32, nominal 5 | 4.016 | 292.87 ms | 288.99 ms | 631.79 ms | 741.19 ms |

At realized 1.607 req/s, A1 reduced TTFT p95 by 17.66% compared with A0. A1 increased the positive TBT p99 from 5.77 to 59.51 ms and only 29 of 32 requests met the absolute Decode SLO. At the same offered trace, corrected P1 increased TTFT p95 by 6.54% compared with P0. Both PD arms met the absolute Decode SLO for 32 of 32 requests. P1 increased positive TBT p99 from 9.58 to 10.27 ms. Relative non-inferiority was not established. This is a screening signal for partial composition, not a qualified speedup. The Agg PCP arm also reported inference-time MoE JIT. The measured points were not adjusted to remove compilation or queue effects.

At realized 4.016 req/s, P1 reduced the mean engine-reported P prefill time from 269.39 to 198.80 ms. Mean P engine queue time increased from 3.17 to 52.72 ms. Mean P HTTP went from 339.34 to 343.71 ms. Mean D HTTP to its first token went from 146.49 to 159.39 ms. TTFT p95 increased by 17.32%. Two P replicas became one two-rank PCP engine, so P service improved without removing the P queue. Both arms transferred 509,607,936 bytes per measured request. Mean NIXL transfer duration increased from 71.69 to 82.65 ms. It is not exclusive DMA time. These measurements do not identify the causal contribution of NVLink contention or break down the entire TTFT tail.

The [physical link counters](evidence/P1_clean_start1/online5.nvlink.json) also validate placement. With four warmups and 32 measured requests, P rank 0 transmitted 17,915,906 KiB more than P rank 1. The two D GPUs received 17,915,906 KiB in total. This agrees with 36 transfers of 486 MiB, apart from counter rounding. In the [P0 repeat](evidence/P0_pad0_start2/online1.nvlink.json), each independent P sent about 8,957,950 KiB. This represents the same transfer payload divided across both P GPUs. The counters measure cumulative payload only. They do not establish temporal overlap between PCP collective traffic and the P-to-D transfer.

Corrected P1 matched P0's full 16-token output on 20 of 32 requests in both long N32 cases. The fixed-length protocol does not measure target-task accuracy. A separate sequential top-five check without PD found only 6 of 8 exact matches between A0 and A1. Two first-divergence winning log-probability margins were 0.50 versus 0.25, and 0.25 versus 0.25. This evidence does not establish that the differences are harmless. Treat these as correctness and mechanism results. Do not report a qualified PCP win.

The corrected P1 matched A1 on all eight sequential 16K requests. Both differed from A0 on the same two requests. P0 also differed from A0 on two requests, but only one of those IDs was shared. The native TP2 PD control applies TP2 to P only. It has no token-axis partition. It matched P0 on four of eight requests and P1 on five of eight. A different parallel execution path can also change Greedy outputs. This does not identify the underlying numerical operation or validate task quality. The exact token and margin comparisons are in [the evidence directory](evidence/).

The [TP2 native PD control](evidence/P_TP2_pad0_start1/) completed both 16K N32 traces. TTFT p95 was 549.21 ms at realized 1.607 req/s and 731.96 ms at 4.016 req/s. Corrected PCP2 gave 529.70 ms and 741.19 ms. Independent native P replicas gave 497.19 ms and 631.79 ms. These measurements do not support selecting a two-rank P engine solely because its prefill step is faster. This condition also provides no correctness basis for a performance claim.

## Native block-size intervention

We changed only the native P0 block size from 16 to 128 tokens on both P and D. These are two independent starts, each with the same order of 16K N32 traces. The larger block size changed the reported KV capacity from 414,240 to 414,208 tokens per rank because of alignment. All 64 requests matched their reference Greedy output. All met the absolute Decode SLO. This is an existing native setting, not a new communication mechanism.

| Realized req/s | P0 B16 TTFT p95 | P0 B128 TTFT p95 | Mean D-to-first HTTP, B16 → B128 | Mean NIXL transfer, B16 → B128 |
|---|---:|---:|---:|---:|
| 1.607 | 517.43 ms | 430.53 ms | 124.66 → 82.76 ms | 59.81 → 13.65 ms |
| 4.016 | 644.46 ms | 541.09 ms | 145.38 → 75.43 ms | 83.10 → 12.22 ms |

At realized 4.016 req/s, both runs transferred 16,307,453,952 bytes across the 32 measured requests. Mean descriptor count decreased from 22,038.75 to 2,279.81 per transfer. Positive TBT p99 decreased from 10.15 to 8.78 ms. TPOT p95 changed from 3.46 to 3.52 ms. The connector counters support a descriptor-granularity explanation for much of the B16 transport cost. They do not measure exclusive GPU transfer time. See [B16](evidence/P0_pad0_start2/), [B128](evidence/P0_b128_start1/), and [the control CSV](control_metrics.csv).

B128 was not tested with PCP. No three-start performance confirmation or qualified quality comparison was completed. The B16 composition finding must not be extrapolated to an optimized B128 PCP producer. No new offloading policy or multi-GPU execution method was evaluated. The decision remains **HOLD** for a PCP serving win. GPU 4–7 were released after cleanup at 23:21:54 KST, with 0 MiB and no compute process on each device.
