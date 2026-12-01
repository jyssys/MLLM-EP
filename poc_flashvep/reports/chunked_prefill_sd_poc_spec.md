# Chunked prefill and speculative co-execution on H200

## Research question

Can aggregated replicas use EAGLE3 or DFlash to sustain high prefill throughput at the decode stall SLO that disaggregation achieves? The investigation tests interference amortization, the marginal cost of co-batched verification, and additional opportunities across replicas. A bounded producer-side EAGLE3 control covers the remaining issue from the parent PD–SD study.

## Measurements and controls

| Item | Contract |
|---|---|
| Primary | Qwen3-8B BF16 with Native AR, EAGLE3 K3, and the trained DFlash block of 16 |
| Secondary | Qwen3-30B-A3B BF16 with EAGLE3 K1 and trained DFlash block of 8 |
| Main supply | H200 GPU5 and GPU6, two TP1 aggregated replicas or Native 1P1D |
| Scale | H200 GPU4–7, four TP1 replicas and matched four-device PD references |
| Native | vLLM 0.26.0 CUDA 12.9, FlashAttention 3, CUDA graphs, async scheduling, HND, packed NIXL where supported |
| Primary target KV | 19,181 pages of 16 tokens per Dense replica for all three decoders |
| Testing opt-in | APC off for the main comparison. APC on is a separate matched control |
| Native transfer | P issues its usual one-token internal probe. D delivers the first client token. All P, transfer, and D waiting counts toward TTFT |
| Arrival | Existing request identity, token IDs and scheduled Poisson trace. Latency starts from the scheduled arrival |
| Decode SLO | TPOT ≤33 ms and each observed inter-token gap ≤34 ms on ≥95% of all offered requests |
| Joint SLO | Decode SLO plus TTFT ≤5 s. Incomplete requests count against attainment |
| Observer guard | A clean/instrumented/clean run qualifies when the maximum absolute shift of TTFT p95, TPOT p95, E2E p95, positive gap p99 and completion wall time is ≤5% and all offered requests complete |

The registered Dense native scheduling caps are 128, 256, 512, 1,024, 2,048, 4,096 and 8,192 rows. V1 DFlash reserves 14 slots per configured sequence on Dense and six on MoE. Its nominal cap therefore adds 1,792 or 768 rows with `max_num_seqs=128`. Worker receipts verify the resolved target cap. These caps bound all target rows. Per-step prefill budgets also depend on actual decode rows.

The measured Dense target weight was 15.2564 GiB per device. Each primary replica kept 306,896 target token slots across 19,181 pages. The added drafter memory and cache occupancy were recorded separately.

| Decoder | Additional drafter weights (GiB) | Allocated target and draft KV (GiB) | Attention layers registered in the cache group |
|---|---:|---:|---:|
| AR | 0.0000 | 42.1458 | 36 |
| EAGLE3 | 1.9036 | 43.3165 | 37 |
| DFlash | 1.9532 | 47.9993 | 41 |

The calibration trace uses the first 64 requests of the fixed 16,384/128 and 4,096/256 workloads at respective requested rates of 1.85 and 5.912 requests/s. Among settings reaching 95% decode attainment, the selection procedure maximizes joint goodput. If every setting misses, it selects the highest decode attainment and then goodput. Full-cohort and independent-restart results retain the calibration decision. Finite rate ladders record realized arrival and request completion rates. Queue stability is assessed from arrival-quartile growth and repeated arrivals.

## Track B replay

The physical worker loads original target and draft weights, captures the first actual proposals and seed from native streaming generation, and builds causal paged KV using the original prompt IDs. A separate request supplies an equal warmed prefill prefix in every paired arm. A fixed-prefill block of rows is measured alone, alongside AR, and alongside verification. The fixed-total control replaces prefill rows with the same AR or verification rows. Arm order changes within each repeat. Recorded stages include target forward, native sampling, padding, graph replay mode and committed proposal counts. The synchronous measurement uses repeated resident KV states and the online experiment includes all native draft, queue and transport work. The eager operator arm measures the first, middle and last model layers with its own uninstrumented controls.

## Decision criteria

Decode and joint SLO, E2E and TTFT are assessed at the same offered load and in the same-SLO operating region. A new candidate needs a further 10% physical signal against the strongest available native control before integration. Promotion also requires original task quality, stable completion, repeated clean N128 runs, and heldout natural traffic. A reduction of zero-gap delivery intervals cannot satisfy the stall gate. Worker-state differences alone cannot satisfy the multi-GPU gate.

The parent study pins checkpoints, dataset versions and model/runtime receipts. Prior and new runs have separate identifiers, and prior figures keep their original evidence level. [Parent experiment spec](https://github.com/jyssys/MLLM-EP/blob/f8c174bdfc639cb97557fbfba002e61164667e6f/poc_flashvep/reports/pd_sd_composability_poc_spec.md)
