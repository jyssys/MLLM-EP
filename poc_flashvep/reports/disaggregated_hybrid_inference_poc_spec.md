# Hybrid parallelism in disaggregated inference

The operating question is whether prefill and drafting can borrow the same Decode GPU at different times and improve the best existing policy. The primary workload uses BF16 Qwen3-8B and Qwen3-0.6B with two H200s. The secondary tracks test fixed-depth Huginn and image-only Qwen2.5-VL. No diffusion model is executed.

## Comparison contracts

| Track | Matched mechanisms | Promotion requirement |
|---|---|---|
| PD speculation | Native AR, ordinary drafting, early draft prefill, early draft tokens, one early verification followed by AR. Native online controls use NIXL, CUDA Graph, an independent D reader, and the previously used FIFO policy. | Verified original target output. At least 10–15% E2E or joint-goodput improvement against the best PD/speculation and FIFO/speculation controls, TTFT p95 and TBT/chunk gaps at most 5% worse, decode SLO at least 95% and noninferior. |
| Looped cache | L0 full single-GPU, L1 full split at recurrence 16, L2 one GPU with stage-local deepest-plane history, L3 the same approximate history across two GPUs. All execute the original recurrent weights and current-token planes. | At least 10–15% physical headroom over the strongest quality-qualified control, plus quality and NLL checks before online integration. |
| Visual speculation | Original BF16 Vision, Prefill and Decode on separate GPUs, full-image VLM draft, reduced-resolution VLM draft and text-only draft. Compare serial and early placement for each draft. | At least 10–15% E2E or goodput headroom against strong EPD plus speculation, TTFT/TBT at most 5% worse, target input and quality preserved. |

The absolute reference is 5 s TTFT, 33 ms TPOT and 34 ms maximum observed delivery gap. Online TTFT starts at scheduled open-loop arrival. Joint goodput includes failures in the denominator and divides the number of all-SLO requests by first scheduled arrival to final completion. Token delivery gaps include co-delivered tokens. Positive delivery-chunk gaps are reported alongside them. GPU event intervals and host launch envelopes are collected separately in the physical probes. A D HTTP-request-free interval admits no conclusion about hardware idleness or the next decode deadline. Future-aware feasibility estimates, if used, retain the OFFLINE_ORACLE label.

Fixed arms use at least 16 output tokens. Natural-EOS arms retain the same prompt order and use the target termination rules. Independent GPU lifetimes, exact checkpoint paths, offered rates, trace hashes and launch arguments are stored with the raw data. If a symmetric batch shape changes BF16 logits, output agreement, first divergence, and Native A/A variability are examined independently of performance.

## First-block contract

The physical runner computes the original Target prefill and first greedy token on P. In the native serving route the internal P probe exports the original Target KV and the D sampler supplies the first user-visible token. D may independently prepare small-model KV and its first block. The original Target accepts the longest matching proposal prefix and commits its own correction or bonus token. Both KV cursors drop rejected rows. A mismatch at the first token discards the early chain and returns to Target AR. Continuation acceptance is measured separately from seed agreement.

A physical arm can advance to serving only after checking total critical path against matched AR and ordinary speculation, draft residency and actual commit gaps. The joint scheduler further requires overlapping evidence for Prefill pressure, D availability and a crossover. Profiling with over 5% perturbation remains DIAGNOSTIC.
