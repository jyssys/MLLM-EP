# Independent replicas and multi-GPU cooperation

## Resource-matched controls

The Qwen3-8B BF16 controls use the frozen 2K–32K input and 16–256 output trace. DP2 runs on GPU5–6 at 3 offered req/s. DP4 runs on GPU4–7 at 6 offered req/s. All replicas keep complete target weights, native CUDA graphs and the same per-replica target KV page count. Every DP4 routing arm uses the same GPUs, scheduled requests and resolved decoder budget. The mixed-input trace gives each worker independent prefill queues, active decode sets and verification demand.

The primary DP4 placement controls use least outstanding requests, round robin and least outstanding declared tokens. The token estimate uses input length and the submitted output cap. It is available at admission. A separate control gives each worker the same independent phase-aware policy. This raises the pure cap to 8,192 and keeps the decode-priority mixed allowance selected by the N64 trials.

The four-GPU placement comparison uses the identical 16K/128 trace at 3.70 offered req/s. It matches DP4 against native packed-NIXL 2P2D and 3P1D. The DFlash arms keep the resolved 8,192-row target budget and apply the context-only query control to each producer. Decode SLO attainment includes every offered request.

## Actual DP4 placement outcomes

Each row is a clean 128-request cohort with realized 5.843 req/s. The first three policies use C128. The phase-aware arm permits C8192 on pure prefills and reserves 128 prefill rows on a mixed round before the decoder allowance.

| Decoder | Placement and runtime policy | TTFT p95 (s) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---|---:|---:|---:|---:|---:|
| AR | Least requests | 10.678 | 14.848 | 12.147 | 128/128 | 2.595 |
| AR | Round robin | 8.382 | 18.084 | 9.882 | 128/128 | 1.711 |
| AR | Least tokens | 8.892 | 15.434 | 10.473 | 128/128 | 2.261 |
| AR | Least requests and phase-aware cap | 6.127 | 16.215 | 7.905 | 125/128 | 3.528 |
| EAGLE3 | Least requests | 16.181 | 15.979 | 16.725 | 117/128 | 0.628 |
| EAGLE3 | Round robin | 10.362 | 16.978 | 11.015 | 123/128 | 1.176 |
| EAGLE3 | Least tokens | 9.860 | 16.504 | 11.057 | 122/128 | 1.535 |
| EAGLE3 | Least requests and phase-aware cap | 3.918 | 19.775 | 5.308 | 114/128 | 4.122 |
| DFlash | Least requests | 18.910 | 17.063 | 19.281 | 118/128 | 0.353 |
| DFlash | Round robin | 12.243 | 17.344 | 12.841 | 124/128 | 0.844 |
| DFlash | Least tokens | 11.544 | 17.561 | 12.805 | 122/128 | 1.176 |
| DFlash | Least requests and phase-aware cap | 7.455 | 21.303 | 9.059 | 116/128 | 2.030 |

For EAGLE3 and DFlash, least-tokens improved E2E p95 by about one third versus least-requests at C128 and restored the absolute decode gate. AR's phase-aware arm delivered the highest qualified joint goodput. Both phase-aware SD arms exceeded the stall allowance on enough requests to miss the gate. The matched DP2 C128 cases at realized 2.921 req/s passed 126, 126 and 124 of 128 for AR, EAGLE3 and DFlash, with E2E p95 of 17.046, 20.964 and 22.192 s. DP2 and DP4 have different total resources, rates and finite queue trajectories.

## Worker-level evidence

At DP4, the joined N64 DFlash trace observed 547 of 2,050 mixed verification rounds on R1 and 722 of 1,581 on R3. The measured mixed target, drafter and sampler cost per committed token ranged from 3.443 to 5.100 ms across replicas. Median accepted proposals were zero on all four DFlash workers and one on all four EAGLE3 workers. The DP4 observer shifts were 10.91% for AR, 19.77% for EAGLE3 and 10.98% for DFlash. These traces are DIAGNOSTIC. Clean route interventions establish that placement and independent worker policy affect the measured Pareto region.

Generic routing recovered substantial losses. The phase-aware speculative cells at this load missed the absolute decode target. The study found no measured cooperative mechanism with at least 10% headroom over the best independent controls after transfer and state costs.

## Same-budget PD allocations on 16K/128

All arms used four H200 GPUs and 3.70 offered req/s. Realized load was 3.603 req/s. The DP4 arms compare the uniform C128 cap and independent phase-aware caps. The PD arms use the corrected producer budget. Every request completed.

| Mode | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---|---:|---:|---:|---:|---:|---:|
| DP4 C128 | AR | 3.183 | 8.188 | 12.197 | 4.211 | 128/128 | 3.385 |
| DP4 C128 | EAGLE3 | 4.072 | 5.387 | 12.339 | 4.585 | 128/128 | 3.220 |
| DP4 C128 | DFlash | 5.683 | 5.594 | 11.944 | 6.172 | 128/128 | 2.100 |
| DP4 C8192/C128 phase-aware | EAGLE3 | 1.473 | 5.448 | 13.569 | 2.029 | 124/128 | 3.414 |
| DP4 C8192/C128 phase-aware | DFlash | 1.440 | 6.067 | 13.575 | 2.000 | 124/128 | 3.414 |
| 2P2D | AR | 1.939 | 6.040 | 12.992 | 2.692 | 128/128 | 3.498 |
| 3P1D | AR | 1.121 | 9.938 | 29.110 | 2.329 | 107/128 | 2.925 |
| 2P2D | EAGLE3 | 2.342 | 4.262 | 12.537 | 2.713 | 127/128 | 3.485 |
| 3P1D | EAGLE3 | 1.166 | 4.942 | 27.265 | 1.688 | 118/128 | 3.242 |
| 2P2D | DFlash with context-only P | 2.106 | 4.567 | 13.703 | 2.443 | 127/128 | 3.446 |
| 3P1D | DFlash with context-only P | 1.112 | 5.312 | 28.099 | 1.475 | 126/128 | 3.460 |

The independent phase-aware controls both passed the absolute gate and reduced E2E p95 versus 2P2D DFlash by about 17–18%. The EAGLE3 and DFlash TPOT p95 values were 19.3% and 32.8% higher than that control. The 3P1D DFlash control improved E2E p95 by 39.6% from 2P2D DFlash and increased positive gap p99 from 13.703 to 28.099 ms. The 2P2D AR result had the highest joint goodput. All these results come from independent replica policies or existing PD allocations. Worker cooperation and PP remain NOT_RUN after the promotion gate.

## Pipeline support

The public vLLM 0.34.0 pipeline path supports auxiliary activation relays for models whose decoder declares the corresponding interface. Qwen3-8B inherits it from Qwen2. The pinned Qwen3 MoE decoder has no such relay. SGLang's DFlash validator requires pipeline size one. A pipeline performance comparison would need to count these activations, bubbles, communication and committed tokens. [vLLM pipeline relay](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py), [SGLang model-based speculator validation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/speculative_hook.py)
