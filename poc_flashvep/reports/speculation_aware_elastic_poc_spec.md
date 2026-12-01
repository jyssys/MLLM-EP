# Speculation-aware architecture selection on H200

The final promotion test fixes Qwen3-8B, EAGLE3 K3 or DFlash's trained block size 16 with 15 proposals. It measures naturally realized verification yield and cost changes in continuous, original-order serving. Independent prompt strata provide a controlled comparison. The model weights, configured K and runtime verification policy remain fixed through each trace. [Fixed-width temporal protocol](sd_fixed_k_temporal_motivation.md)

The preceding width intervention uses identical EAGLE3 checkpoints, BF16 target, prompt token IDs, output budget, arrivals and physical GPUs at widths 1, 3 and 5. Its representative trace is 16K input and 128 generated tokens at 1.85 offered req/s. AR anchors the response to decode cost. Native DFlash query-skip and context-only producer controls reuse the parent experiment's verified state contract.

Phase-aware DP2 keeps the 8,192 pure cap and a 128-row mixed prefill allowance. The paired 1P1D control uses packed HND NIXL on the pinned vLLM 0.26.0 runtime and a resolved 8,192 target-row cap. Both paths retain FA3, CUDA graphs, independent response reading, and 19,181 effective target KV blocks on the Dense model. APC starts off. The short trace also has the parent study's strong C256 aggregated control. A PD producer with a separately tuned proposal width is a sensitivity control whenever it improves the PD baseline.

The Dense layout receipt gives 306,896 effective target cache tokens and 15.256 GiB of target parameters per GPU. EAGLE3 adds 1.904 GiB of parameters and moves the physical cache allocation from 42.146 to 43.316 GiB. DFlash adds 1.953 GiB of parameters and uses 47.999 GiB of physical cache. The two architectures retain the same effective target pages for each decoder. A dedicated P and its destination D use overlapping cache capacity for a transferred request. The DP replicas handle independent requests. The hardware topology reports NV18 across all measured pairs. GPU5–6 are used for two-worker comparisons and GPU4–7 for four workers.

| Checkpoint used by the Dense arms | Frozen revision |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| RedHatAI/Qwen3-8B-speculator.eagle3 | `08610ffa01dd9f16731fe8f627b85905b6aa51c4` |
| z-lab/Qwen3-8B-DFlash-b16 | `9b41424b7109f9c5413454f481b09a82b85333f4` |

The campaign environment receipt preserves installed package versions, local config hashes, the physical device map, checkpoint revisions, and the approved burner state at collection. Each native launch keeps its command and real cache layout. The fixed-width timing captures start with the ordinary native engine contract and add sampled CUDA scopes and retirement bookkeeping during the matched monitored runs. [Reproduction commands and raw artifacts](../speculation_aware_elastic_serving/README.md)

The first online pass covers 16K/128, 4K/256, and 16K/64 at fixed offered rates. A second screen varies context, requested outputs and offered load. It includes 8K/128 at 2.30 and 3.70 req/s because this context is between the initial shorter and longer regimes. Each architecture comparison keeps all three quantities fixed. Native service snapshots and independent P-only/D-only calibrations provide the measured inputs for the conventional cost model. DFlash's nominal scheduler reservation and resolved target cap are recorded separately.

The 8K follow-up adds two independent N128 restarts and resubmits the second 64 source IDs outside the screening prefix. After the 3.70 req/s K3 interval overlapped zero, the exploratory 4.10 and 4.30 req/s pairs were selected before running them. Both loads approach the independently measured 8K EAGLE3 P-only reference of about 4.36 req/s. These observations are exploratory and are eligible for confirmation if the rank change is substantial and both arms satisfy the decode requirements.

Decode attainment uses all offered requests and requires TPOT at most 33 ms and every observed delivery stall at most 34 ms. The absolute attainment gate is 95% and joint goodput additionally requires TTFT at most 5 s. A change in feasibility and a latency-ranking reversal among feasible arms are reported separately. Relative TPOT and positive-gap protection is a separate 5% margin. Same-policy restart variation, paired requests and heldout trace evidence qualify any rank change.

The promotion gate requires a sustained, protected reversal while the drafter's width is fixed, incremental explanation beyond measured SD service costs under a fixed calibration budget, and at least 10% net headroom after observed detection and transition costs. Dynamic request routing, drained worker role changes and in-flight migration are distinct interventions. Any gated-out phase remains NOT_RUN. [Parent pinned controls](https://github.com/jyssys/MLLM-EP/blob/651532fda0c6519ff316b8ad17fe3f7e03d07117/poc_flashvep/reports/chunked_prefill_sd_final_summary.md)
