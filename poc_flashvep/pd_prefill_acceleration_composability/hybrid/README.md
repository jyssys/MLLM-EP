# Track A: native hybrid model support and same-checkpoint serving

## What this test can establish

This test compares aggregated serving and physical prefill–decode (PD) serving on the same Qwen3.5-9B checkpoint. It does not turn off any layer type. It cannot measure the causal effect of hybrid attention against dense attention. The repeated-prefix test toggles automatic prefix caching (APC) on the same checkpoint. Its 16K trace is a cache-reuse control, not a natural traffic trace.

## Execution contract

- Model: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16 text-only inference and original FP32 recurrent state. There is no speculative decoding or quantization.
- Hardware: H100 SXM 80 GB, GPUs 0 and 1. The UUIDs are in each `launch.json`. Agg uses two independent TP1 replicas. Physical PD uses TP1 P and TP1 D. The same benchmark client dispatches both arms and moves the native NIXL descriptor from P to D.
- v0.26 run: vLLM `0.26.0+cu129`, PyTorch `2.11.0+cu129`, NIXL `1.4.1`. The engine logs show FlashInfer GDN, FlashAttention full attention, chunked prefill, and compiled execution with `FULL_AND_PIECEWISE` graphs. Each engine has an 8 GiB KV cache budget, a 33,792-token context limit, an 8,192-token batch budget, and a 32-request scheduling limit. The scheduling limits are not observed batch sizes.
- Fixed-output controls: greedy temperature 0; exactly 16 or 128 tokens. The benchmark stores raw token IDs, delivery timestamps, stage envelopes and Prometheus counters. Request starts use the scheduled arrival time. APC is off except in the matching on/off experiments.
- Prompts: contiguous document excerpts from [LongBench v1](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672), preceded by a fixed summarization instruction. The frozen manifests record source hashes, tokenizer snapshot, exact input IDs and arrival offsets. There is no request padding. The repeated-prefix control uses a common original document excerpt and a different synthetic review suffix per request.
- PD first token: the benchmark discards the internal P response token and sends the native descriptor to D. D receives the first `L−1` prompt tokens as state, computes the final prompt token, and emits the response stream. This follows the [vLLM native NIXL proxy contract](https://github.com/vllm-project/vllm/blob/v0.26.0/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py).

## Support and physical accounting

`FAILED_EXECUTION`: The first launch lacked the selected environment's `ninja` directory on `PATH`. The FlashInfer GDN JIT failed before serving any requests. `servers.py` now prepends the selected interpreter's directory. The next launch hit the native NIXL 3-read Mamba layout assertion. The required `VLLM_SSM_CONV_STATE_LAYOUT=DS` sets the convolution tensor order to `(dimension, state_len)` for contiguous transfer subregions. The DS control does not change model weights or attention semantics. The server sets DS and HND for both arms. In the first successful PD launch, NIXL selected HND itself.

`STRUCTURAL_ACCOUNTING`: The checkpoint has 8 full-attention layers and 24 gated-delta layers. At TP1, full-attention KV uses 32,768 bytes per prompt token across the whole model. For the 24 gated-delta layers, the BF16 convolution state uses 24 × 49,152 bytes and the FP32 recurrent state uses 24 × 2,097,152 bytes. Their total is 51,511,296 bytes (49.125 MiB) for one terminal state. A full-attention page is 528 tokens in the v0.26 APC-off execution. Thus an APC-off transfer of the first 4,095 prompt tokens is 49.125 + 8 × 16.5 = 181.125 MiB. At 16,383 tokens it is 49.125 + 32 × 16.5 = 577.125 MiB. The connector counters provide the measured comparison. This calculation does not estimate DMA time or GPU idle time.

`MEASURED_ONLINE_SCREEN`: Both smoke runs completed 8/8 requests. At 4,096/16 tokens, D reported 8 transfers, 181.125 MiB per transfer and 6.121 ms mean connector transfer duration. At 16,384/16 tokens, D reported 8 transfers, 577.125 MiB per transfer and 10.132 ms mean duration. These are D-reported `xferDuration` and `totalBytes`, not a GPU-exclusive or TTFT decomposition. The timing includes neither prefill work before NIXL nor all D admission work. The backend uses local UCX CUDA transfer on the same NVSwitch host; these are not inter-host transfer measurements.

## v0.26 same-checkpoint screen

All requests completed in both arms. These are single-start results. The nominal arrival rates are the Poisson generator targets. For example, the 32-request nominal 2 req/s traces realized 1.732 req/s. Goodput uses the frozen 5,000 ms TTFT, all positive delivery gaps at most 34 ms, and request TPOT at most 33 ms thresholds. The denominator lasts from the first scheduled arrival to the final completion. It is not sustainable capacity.

| Input/output tokens | N | Nominal req/s | Exact Agg/PD token matches | TTFT p95 Agg/PD (ms) | TBT p99 Agg/PD (ms) | TPOT p95 Agg/PD (ms) | Decode passes Agg/PD | Joint goodput Agg/PD (output tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096/16 | 8 | 1 | 6/8 | 185.19 / 694.53 | 27.85 / 27.38 | 9.95 / 7.77 | 7 / 8 | 23.37 / 23.73 |
| 16,384/16 | 8 | 1 | 7/8 | 683.57 / 1,201.53 | 178.03 / 8.40 | 23.52 / 6.10 | 7 / 8 | 21.91 / 24.58 |
| 4,096/128 | 32 | 2 | 9/32 | 158.41 / 330.82 | 44.23 / 14.36 | 8.69 / 7.13 | 14 / 32 | 94.64 / 215.90 |
| 16,384/16 | 32 | 2 | 27/32 | 686.93 / 2,091.55 | 214.46 / 8.05 | 35.22 / 5.86 | 25 / 32 | 21.68 / 27.23 |
| 32,768/32 | 8 | 1 | 4/8 | 1,587.05 / 3,248.07 | 239.43 / 8.50 | 53.11 / 5.96 | 5 / 8 | 27.98 / 31.99 |

`CORRECTNESS_NOT_ESTABLISHED`: The long-generation screen matched 9/32 across Agg and PD. A second Agg run on the same server start matched the first Agg run on 24/32. This proves the trace does not force identical batch-dependent execution even within one architecture. It does not explain all Agg/PD differences or establish preserved task quality. Do not promote the table to an exact-output performance result. No profile or intervention separates GDN, scheduling, and transport costs in these TTFT results.

## v0.32 native transport cross-check

The official `0.32.0+cu129` wheel, PyTorch `2.13.0+cu129`, and the same NIXL `1.4.1` support the same native TP1 setup. These runs did not change the installed vLLM source. They use a separate compile cache. The same DS/HND layouts produced the same measured payload per request: 181.125 MiB for 4,096 tokens and 577.125 MiB for 16,384 tokens. Mean connector duration was 9.489 ms and 10.279 ms, respectively (32 transfers per point). The [telemetry CSV](hybrid_nixl_transport.csv) preserves the counts and source paths. The [figure](hybrid_nixl_transport.png) omits the unmeasured 32K point for v0.32. It does not show a runtime-generation speedup.

| Input/output tokens | N | Nominal req/s | Exact Agg/PD token matches | TTFT p95 Agg/PD (ms) | TBT p99 Agg/PD (ms) | TPOT p95 Agg/PD (ms) | Decode passes Agg/PD | Joint goodput Agg/PD (output tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096/16 | 8 | 1 | 8/8 | 152.55 / 277.71 | 43.43 / 10.83 | 11.02 / 6.74 | 7 / 8 | 23.42 / 26.54 |
| 16,384/16 | 8 | 1 | 7/8 | 689.13 / 1,197.52 | 170.45 / 7.52 | 23.16 / 5.49 | 7 / 8 | 21.92 / 24.59 |
| 4,096/128 | 32 | 2 | 12/32 | 142.97 / 319.81 | 48.59 / 12.40 | 8.55 / 7.07 | 14 / 32 | 94.74 / 216.06 |
| 16,384/16 | 32 | 2 | 23/32 | 677.14 / 2,039.87 | 213.72 / 7.44 | 34.32 / 5.52 | 24 / 32 | 20.81 / 27.24 |

`CORRECTNESS_ONLY_SERIAL`: A separate serial top-8 comparison matched 7/8 4K requests. For the one mismatch, the first difference is output token 14. Agg reports a 0.000 log-prob margin between the two selected tokens. PD reports a 0.125 margin in favor of the other token. The largest log-prob difference in shared top-8 tokens with identical preceding tokens was 0.745 log units. This supports a near-tie explanation for that selection only. It does not isolate cache handoff from the `L−1`/final-token geometry or prove that all differences are harmless. `HOLD_CORRECTNESS` applies to a diverse exact-output main comparison. No task-quality gate was run on these controlled excerpts.

## Hybrid APC: four-arm v0.32 screen

The diagnostic workload has 32 requests with an identical 16,384-token document prefix and a distinct review suffix. This is a constructed reuse control, not a claim about natural cache-hit rates. The trace has 1.732 realized offered req/s. The D server and the two Agg replicas use the warmups specified in the same manifest. Each arm generates exactly 16 tokens per request. All 32 token sequences match across all four arms.

| Arm | TTFT p95 (ms) | TBT p99 (ms) | TPOT p95 (ms) | Largest gap (ms) | Decode passes | Joint goodput (output tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agg APC off | 685.34 | 212.95 | 33.63 | 221.06 | 23/32 | 19.94 |
| Agg APC on | 358.12 | 8.91 | 5.89 | 21.06 | 32/32 | 28.31 |
| PD APC off | 2,268.62 | 7.62 | 5.63 | 10.25 | 32/32 | 27.23 |
| PD APC on | 348.95 | 19.58 | 6.38 | 40.43 | 31/32 | 27.30 |

`MEASURED_ONLINE_SCREEN`: On this trace, APC improves TTFT p95 in both architectures. The first-start speedup was 1.91× in Agg and 6.50× in PD. This is not a loss of TTFT composability. The decode tails move in opposite directions in these starts. PD with APC meets the 95% absolute decode attainment threshold at 31/32. It exceeds the 5% relative degradation limit on both TBT p99 and TPOT p95 at the point estimate. The absolute and relative gates answer different questions.

P APC hits 523,776 of 524,791 queried input tokens. D local APC hits 523,776 of 524,823 queried tokens; D imports 1,015 tokens for the remaining remote continuation across the cohort. NIXL payload falls from 577.125 to 65.625 MiB per request. With one 16.5 MiB attention page left, the 49.125 MiB recurrent/conv state accounts for 74.86% of the remaining measured payload. This is structural accounting checked against the connector's byte count. The smaller payload does not prove decode protection. APC also changes the native Mamba cache mode from `none` to `align` and reduces the reported cache capacity from 250,161 to 239,440 tokens at the same 8 GiB allocation.

`TRACE_ANALYSIS`: P's HTTP p95 falls from 2,182.74 to 197.64 ms. D's submit-to-first p95 rises from 85.98 to 148.69 ms. These two percentiles are not additive. The D submission interarrival p05 falls from 225.73 to 7.09 ms. The largest APC-on gap occurs during two other D submit-to-first envelopes. The largest APC-off gap for the same request overlaps none. This supports a burst-interference hypothesis. It does not identify the GPU kernel, transfer, or scheduler operation that delayed that token. The [trace analysis](pd032_apc_tail_trace.json) and [factorial audit](compare032_apc_factorial_n1.json) preserve the evidence.

### Three independent paired PD starts

`MEASURED_ONLINE`: The OFF/ON order is reversed in pair 2 and restored in pair 3. Every start has 32/32 exact token matches to Agg APC-off. The 192 comparisons use the same 32 requests across six server starts. The unit of inference is the start pair, not a request or a token. The interval is a two-sided 95% Student t interval (2 degrees of freedom) on three paired log ratios, back-transformed. It is specific to this cache-hot trace and GPU pair.

| Metric | APC-on / APC-off | Paired 95% CI |
|---|---:|---:|
| TTFT p95 | 0.145 | [0.128, 0.164] |
| TBT p99 | 2.470 | [1.969, 3.099] |
| TPOT p95 | 1.166 | [1.093, 1.245] |
| Joint SLO-goodput | 1.00261 | [1.00179, 1.00342] |
| D submission interarrival p05 | 0.0318 | [0.0307, 0.0329] |
| D submit-to-first p95 | 1.553 | [1.164, 2.074] |
| P HTTP p95 | 0.0855 | [0.0756, 0.0967] |
| NIXL mean connector transfer duration | 0.535 | [0.407, 0.703] |

All three OFF starts passed the absolute decode SLO for 32/32 requests. All three ON starts passed it for 31/32 requests (96.875%). Thus ON meets the 95% absolute attainment threshold but fails the relative 5% guard on both decode metrics. The ON maximum gaps were 39.66–41.28 ms; the OFF maximum gaps were 10.25–32.28 ms. A shorter finite-cohort denominator more than offsets the loss of 16 qualified tokens per start, but the resulting goodput change is only 0.26%. There is no serving GO.

Each ON maximum gap overlaps two other D submit-to-first envelopes. Each OFF maximum gap overlaps none. The [start-level CSV](pd032_apc_paired_n3.csv), [statistics](pd032_apc_paired_n3.json), and [figure](pd032_apc_paired_n3.png) preserve the values. The relation holds across restarts, but these host timestamps do not identify a GPU kernel or prove that the NIXL read itself causes the gap.

### Prespecified diagnostic controls

- `--d-apc`: Run the same trace with APC off on P and on on D. Native NIXL validation and fail-on-load remain enabled. This measures the effect of changing the receiver's cache policy without accelerating P intentionally. Compare cache hit counts, D submission interarrival, and tails with both-off and both-on runs.
- `--apc --d-max-seqs 1`: Run the same trace with APC on both stages and the D scheduler request cap reduced from 32 to 1. Keep P at 32 and both 8,192-token and 8 GiB limits unchanged. Test whether limiting D concurrency protects delivery tails at a TTFT or goodput cost. A scheduler cap is not a measurement of actual batch size.

Both are single-start controls. Both must pass the same exact-token check and report actual NIXL consumption. Neither is an alternative primary baseline or a new scheduling method.

`MEASURED_ONLINE_DIAGNOSTIC` (P off, D on): Native NIXL completed 32 pulls without failures. All 32 requests matched the reference tokens and passed the absolute decode SLO. P recorded zero APC queries and hits. D hit 523,776 of 524,823 local queried tokens, and it imported 1,015 remote tokens. This is the same cache-hit profile and 65.625 MiB payload per pull as both-ON. The D-only mean connector duration was 3.589 ms.

D submission interarrival p05 was 224.55 ms, within the 223.26–227.76 ms both-OFF range. With both ON it was 7.07–7.34 ms. The D-only TBT p99 was 9.10 ms, TPOT p95 was 5.74 ms, and the maximum gap was 29.51 ms. No other D submit-to-first envelope overlapped that gap. The D-only TTFT p95 was 2,250.78 ms. These results show that the receiver's cache policy and the reduced byte count are not sufficient to reproduce the both-ON tail. The one-factor receiver control supports the hypothesis that accelerating P changes the D submission spacing and exposes overlapping D preparation. It does not separate remote READ, scheduler work, and CUDA operations within those overlapping envelopes. The [receiver-control trace](pd032_d_only_tail_trace.json) shows the boundary times.

`MEASURED_ONLINE_DIAGNOSTIC` (both on, D cap 1): All 32 requests match the reference tokens. D records 32 native pulls without failures and the same 65.625 MiB per pull. D submission interarrival p05 stays low at 7.27 ms. TBT p99 falls to 9.44 ms, TPOT p95 is 5.87 ms, and the maximum gap falls to 11.46 ms. All 32 requests pass the absolute decode SLO. Joint SLO-goodput is 28.17 output tok/s.

The D cap increases TTFT p95 to 396.60 ms, compared with 317.83–348.95 ms across the three both-ON cap-32 starts. The D submit-to-first p95 rises to 222.61 ms. The cap alters the admission/queue trade-off even though upstream submissions remain clustered. This is evidence that a stock scheduler knob can suppress the large gaps on this trace. It does not establish relative decode non-inferiority or a general optimum. The [diagnostic CSV](pd032_apc_controls.csv) and [cache/transfer counters](pd032_apc_controls.json) are reproducible from the raw runs.

## Decision and limits

- `SUPPORTED`: native same-GPU-pair TP1 hybrid PD on both tested vLLM releases, with valid DS/HND state transfer. General exact-output performance remains `HOLD_CORRECTNESS` on the diverse controlled excerpts.
- `REPRODUCED_ON_TESTED_TRACE`: native APC sharply improves PD TTFT on the exact cache-hot control but regresses decode tails on the stock cap-32 configuration. Receiver APC alone does not reproduce those tails at the slower P release rate. A native D cap of 1 mitigates them in a single diagnostic while increasing TTFT.
- `NO_SERVING_GO`: the three cap-32 pairs fail the relative decode gate. The cap-1 diagnostic does not establish a paired relative CI or a gain over the cache-enabled Agg arm. A new multi-GPU method is not justified by this trace alone. A D-ingress pacing experiment or GPU/host timeline would be needed to separate queueing and arrival effects from the exact decoder-side operation. No profiler was used, and no GPU-exclusive cost or sustainable capacity is claimed.
- `NOT_RUN`: GDN-backend ablation, other hybrid checkpoints, additional traffic distributions, and multi-host transport. Experiments used only the approved GPU0–1 pair. The last diagnostic processes were closed and the pair was confirmed to have no compute processes before returning the lease.

## Minimal reproduction

Use a free authorized two-GPU pair. Stop only the processes that this launcher owns. The benchmark records failed requests and does not silently retry missing state.

```bash
HYB_TRACK=poc_flashvep/pd_prefill_acceleration_composability/hybrid
HYB_PYTHON=/home/esjung/.venvs/looped-pd-abc/bin/python
HYB_MODEL=/home/esjung/.cache/hf-pd-prefill-composability/hybrid/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a

"$HYB_PYTHON" -B -m poc_flashvep.pd_prefill_acceleration_composability.hybrid.servers \
  --python "$HYB_PYTHON" --model "$HYB_MODEL" --arm pd --gpus 0,1 --output ./pd_repro
```

In a separate terminal, use the same variables and run:

```bash
"$HYB_PYTHON" -B -m poc_flashvep.pd_prefill_acceleration_composability.benchmark \
  --manifest "$HYB_TRACK/frozen/smoke4k.json" --model qwen35_9b \
  --prefill http://127.0.0.1:29610 --decode http://127.0.0.1:29611 \
  --output ./pd_repro/smoke4k.json
```

Stop this launcher with Ctrl+C. Repeat with `--arm agg`, a new output directory, and benchmark argument `--agg http://127.0.0.1:29610,http://127.0.0.1:29611` instead of `--prefill` and `--decode`. For APC, use `--apc` on the server launcher and `frozen/apc16k_reuse.json` for both APC arms.

The whole prompt-token manifests remain in the original worktree's ignored `frozen/` directory. The [provenance receipt](frozen_manifest_receipt.json) contains the model snapshot, source member digests, source request IDs, prompt hashes, exact arrival offsets, and whole-file hashes. It does not contain prompt text or input token IDs. On a new host, download the pinned model snapshot and LongBench `data.zip` before generating the manifests. `HYB_SOURCE` must point to that ZIP file.

```bash
mkdir -p "$HYB_TRACK/frozen"
HYB_FREEZE=poc_flashvep.pd_prefill_acceleration_composability.hybrid.freeze
freeze_hyb() {
  trial_name=$1
  shift
  "$HYB_PYTHON" -B -m "$HYB_FREEZE" --model "$HYB_MODEL" --source "$HYB_SOURCE" \
    --seed 20261203 --warmups 2 --output "$HYB_TRACK/frozen/$trial_name.json" "$@"
}
freeze_hyb smoke4k   --member gov_report --length 4096  --output-tokens 16  --requests 8  --rate 1
freeze_hyb smoke16k  --member gov_report --length 16384 --output-tokens 16  --requests 8  --rate 1
freeze_hyb screen4k  --member gov_report --length 4096  --output-tokens 128 --requests 32 --rate 2
freeze_hyb screen16k --member mixed      --length 16384 --output-tokens 16  --requests 32 --rate 2
freeze_hyb screen32k --member mixed      --length 32768 --output-tokens 32  --requests 8  --rate 1
"$HYB_PYTHON" -B -m poc_flashvep.pd_prefill_acceleration_composability.hybrid.freeze_apc \
  --source "$HYB_TRACK/frozen/screen16k.json" --model "$HYB_MODEL" \
  --output "$HYB_TRACK/frozen/apc16k_reuse.json"
```

The manifest includes the local path to the model snapshot. Changing that path changes the whole-file SHA even if the workload is identical. Match each source ID, token SHA, and arrival offset against the receipt on the new host. Use the rebuilt manifest unchanged in every arm.
