# Fixed-width serving capacity boundaries

## Independent stage measurements

The matched calibration uses original 8–16K prompts with fixed 512-token outputs. The samples from each source have essentially the same average and closely matched individual input lengths. The producer-only arm emits one internal token after its prefill. It uses the same effective 8,192 target-row budget and 19,181 target cache blocks as the packed online mode. DFlash uses its context-only producer. The saturated 64-request producer rates are `MEASURED_PHYSICAL`.

| Drafter | GovReport tok/s and req/s | Mixed tok/s and req/s | Repository issues tok/s and req/s |
|---|---:|---:|---:|
| DFlash K15 | 34,026 / 2.839 | 33,872 / 2.828 | 33,899 / 2.829 |
| EAGLE3 K3 | 33,299 / 2.779 | 33,165 / 2.768 | 33,182 / 2.769 |

The decode stage reads real KV exported by a separate prefill worker before measurement. The timed receiver path includes transfer and decode admission. Each 512-token output uses the same GPU, drafter, BF16 target, and cache budget. The stage counts include every request in the burst. The table reports DFlash receiver throughput and decode attainment under the 33 ms TPOT and 34 ms positive-stall limits.

| Concurrent requests | GovReport tok/s and passed | Interleaved tok/s and passed | Repository issues tok/s and passed |
|---:|---:|---:|---:|
| 4 | 741 / 4 of 4 | 751 / 4 of 4 | 847 / 3 of 4 |
| 8 | 1,156 / 5 of 8 | 1,168 / 7 of 8 | 1,277 / 8 of 8 |
| 16 | 1,276 / 1 of 16 | 1,398 / 14 of 16 | 1,523 / 15 of 16 |
| 24 | 1,488 / 2 of 24 | 1,551 / 2 of 24 | 1,710 / 13 of 24 |

At batch 8 the DFlash accepted-plus-seed means are 1.937 and 2.406 for the document and code sets. The code burst delivers 10.5% more output tokens/s. The exact attainment counts indicate a promising SLO boundary and have small-sample uncertainty. The comparable EAGLE3 batch delivers 1,153 tok/s at 8/8 for documents and 1,335 tok/s at 7/8 for code, with accepted-plus-seed means of 1.935 and 2.228. More efficient verification does not determine the receiver's worst gap by itself.

## Independent load selection

The matched producer result puts a two-producer supply near 5.66 req/s. The DFlash screen chooses 4.807, 5.655, and 6.334 offered req/s for fixed 128 outputs using measured stage rates. It also tests fixed 256 outputs at 2.788 req/s and fixed 512 outputs at 1.394 req/s. The open-loop N128 seed realizes about 85.6% of its nominal rate in these arms. The reported rates distinguish commanded offer, realized schedule, and completed throughput. Finite bursts and these cohorts provide screening measurements around the boundaries.

An additional independent arrival seed realizes 99.6% of its nominal rate. Its longer-output probes test single-D pressure near 4.30 req/s with 256 outputs and the single-P and two-D boundary near 2.70 and 3.05 req/s with 512 outputs. The earlier fixed-128 contrast collapsed before the late high-yield code segment. That motivated the longer-output probes. Source identity, checkpoint, proposal count, and model weights otherwise stay fixed.

## Completed four-GPU screen

The initial screen served 8,960 of 8,960 offered requests across 70 N128 cohorts. It compares DP4 phase128, DP4 C256, DP4 C512, packed 1P3D, 2P2D, and 3P1D, and a static 1P1D plus DP2 hybrid with a 50% PD selection share. Each pair uses the same scheduled arrivals on the same four devices. All endpoints record `MEASURED_ONLINE` evidence.

| Output | Realized req/s | Feasible E2E leader on GovReport | Feasible E2E leader on repository issues |
|---:|---:|---|---|
| 128 | 4.113 | 3P1D, 1.331 s, 126/128 decode | 3P1D, 1.344 s, 128/128 decode |
| 128 | 4.839 | 2P2D, 1.693 s, 128/128 decode | Hybrid, 1.725 s, 128/128 decode |
| 128 | 5.420 | Hybrid, 1.974 s, 128/128 decode | 2P2D, 2.049 s, 128/128 decode |
| 256 | 2.386 | 2P2D, 1.798 s, 128/128 decode | 2P2D, 1.742 s, 128/128 decode |
| 512 | 1.193 | 2P2D, 2.877 s, 128/128 decode | DP4 phase128, 2.705 s, 128/128 decode |

The 128-output result has almost equal native round yield across the two domains. Rank changes at higher offer therefore require caution before assigning an SD-specific mechanism. At 256 outputs the previously flagged DP4 versus 3P1D reversal disappears from the best-arm comparison once 2P2D is included. The 512-output point preserves a rank reversal in the best observed configurations and has a larger observed yield separation. Its paired uncertainty and the repeat tests determine how to classify it. [Replication analysis](sd_fixed_k_crossover_replication.md)

## Independent arrivals under higher decode demand

Five four-GPU placements complete all 3,840 offered requests in 30 new N128 cohorts. Packed 2P2D is the absolute-feasible E2E leader in both domains at each of the three sampled operating points. A higher DFlash yield expands the stall margin for individual placements. On fixed 512 outputs at 2.70 offered req/s, 3P1D rises from 29/128 decode passes on documents to 89/128 on repository issues. Its accepted-plus-seed tokens per round rise from 1.934 to 2.447. Both pass counts remain below 95%. With two D workers, 2P2D reaches 123/128 and 128/128 and has E2E p95 of 3.923 s and 3.393 s in the same two cohorts.

| Fixed output and offered QPS | DP4 C256 decode passes low / high | 2P2D decode passes low / high | 2P2D E2E p95 low / high | Joint goodput leader low / high |
|---|---:|---:|---:|---|
| 512 at 2.70 req/s | 115 / 128 | 123 / 128 | 3.923 / 3.393 s | DP4 phase128 / DP4 C256 |
| 512 at 3.05 req/s | 119 / 128 | 128 / 128 | 4.198 / 3.780 s | 2P2D / DP4 C256 |
| 256 at 4.30 req/s | 111 / 128 | 122 / 125 | 2.721 / 2.722 s | 2P2D / DP4 C256 |

Each pass count is out of 128 offered requests. The fixed C256 baseline falls below the absolute stall requirement in the lower-yield domain and meets it in the higher-yield domain at all three sampled points. The best feasible latency placement stays fixed. At 3.05 and 4.30 req/s the best observed joint-goodput architecture changes from PD to DP, with high-yield advantages of 0.009 and 0.050 req/s over 2P2D. These differences are about 0.3% and 1.2% and include end-of-cohort drain time. The small winner differences do not establish substantial dynamic headroom.

## Independent conversation-versus-document stages

A second 8–16K control pairs unique GovReport documents and WildChat conversations, with no overlap between the calibration and held-out document or conversation folds. The absolute input-length discrepancy averages 40 tokens in calibration and 30 tokens in the held-out pairs. The 64-request producer-only calibration reaches 3.345 req/s on documents and 3.337 on conversations. Both outputs are fixed to 512 during the separate receiver calibration.

| Concurrent decode requests | GovReport tok/s and passes | WildChat tok/s and passes | Accepted plus seed low / high |
|---:|---:|---:|---:|
| 4 | 811 / 0 of 4 | 970 / 4 of 4 | 2.007 / 2.560 |
| 8 | 1,098 / 8 of 8 | 1,190 / 5 of 8 | 1.951 / 2.293 |
| 16 | 1,521 / 1 of 16 | 1,542 / 15 of 16 | 2.040 / 2.311 |
| 24 | 1,646 / 3 of 24 | 1,633 / 10 of 24 | 2.000 / 2.181 |

On this split the higher-yield cohort does not have the higher maximum SLO-qualified burst rate. Attainment at small batch sizes is sensitive to the largest individual gap. The midpoint of the two measured qualifying decode rates is 2.019 req/s at 512 output tokens and below the measured single-producer supply. This selects the offered load for the independent conversation-versus-document replay. It is a search point from the calibrated receiver and does not estimate sustained capacity.

## Two, four, and eight physical H200s

The scale check uses the held-out document and repository issue prompts, fixed 512 outputs, and 0.675 offered req/s per GPU. The two-GPU arms use 64 requests and the four- and eight-GPU arms use 128. The arrival schedules are fixed within each physical comparison. Scaling can change realized arrivals, queue geometry, and the number of decoders. These finite results compare placements within each scale.

| H200s and offered req/s | Best feasible on low yield | Best feasible on high yield | Largest low-yield decode pass count |
|---|---|---|---|
| 2 at 1.35 | None | 1P1D, 3.287 s, 63/64 | 55/64, 1P1D |
| 4 at 2.70 | 2P2D, 3.923 s, 123/128 | 2P2D, 3.393 s, 128/128 | 128/128, DP4 phase128 |
| 8 at 5.40 | None | 4P4D, 3.239 s, 128/128 | 113/128, 4P4D |

All offered requests complete in the scale probes. Two-GPU 1P1D and eight-GPU 4P4D are the unfiltered E2E leaders in both yield strata at their respective scale. Additional high-yield eight-GPU feasibility comes from DP8 C256 at 127/128 and DP8 phase128 at 124/128. Packed 6P2D misses in both strata, at 51/128 and 116/128. The eight-GPU high-yield p95 advantage of 4P4D over DP8 C256 is 272 ms, with a paired interval of +134 to +454 ms for DP8 minus PD. At two GPUs, phase-aware DP2 has higher joint goodput on high yield despite the slower eligible E2E. The scale endpoints show a fixed-width shift in whether a feasible layout exists, without a reproducible latency rank reversal between eligible layouts.
