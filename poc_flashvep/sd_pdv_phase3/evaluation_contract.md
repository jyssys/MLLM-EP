# Phase III evaluation contract

## Scope and comparisons

Use two H100 SXM 80 GB GPUs per comparison. Keep the GPU UUID pair fixed within
each comparison. Use TP1, BF16, the pinned Qwen3 Target and Draft checkpoints,
and vLLM V2. Reuse the Phase II HTTP boundary and SLO.

Use LongBench source text without padding for fixed-shape comparisons. Keep
these results separate from natural-EOS results. Separate the previous Phase I
and Phase II prompts from the new confirmatory manifest at the source-record
level. Older hold-out data used in Phase III design is development data for
this campaign. Do not use new confirmatory outputs to tune any arm.

Evaluate these primary conditions:

| Workload | Method | Purpose |
|---|---|---|
| 4,096 input / 256 output | Independent Draft K5 | Original overlap failure, baseline and causal controls |
| 1,024 input / 512 output | Independent Draft K8 | Qualified high Draft demand |
| 16,384 input / 128 output | EAGLE3 K5 | Long prefill and Target contention |
| 1,024 input / 512 output | DFlash K15 | Low Draft demand relative to Verify |
| Natural EOS | EAGLE3 or DFlash | Verify transfer beyond fixed output length |

Use measured capacity from screening to set one high load per core condition.
Use the highest same-pair reference load for which at least one strong
conventional baseline meets SLO in at least 90% of the finite screening cohort.
Keep the 1.35 req/s Independent K5 overlap comparison as a separate control.
Use identical offered loads for each candidate. The finite screening threshold
selects a load; it does not establish sustainable capacity.

Compare tuned Agg AR, PD AR, Agg SD, Native PD+SD, and the parallel placement
controls where they run. Use the placement with the highest matched SLO
goodput as the main baseline. Retain the other baselines and show latency
trade-offs. An implementation change to the Native Draft decode graph applies
to both the pipeline and Native baselines in a tuned comparison.

## Promotion gates

1. Check greedy output tokens. For performance confirmation, use the same
   prompts, max output budgets, sampling policy, and KV configuration. Retain
   incomplete and failed requests in the SLO denominator.
2. Require complete open-loop online serving, unchanged model weights, and
   persistent state. Confirm actual cross-request kernel overlap on distinct
   physical UUIDs. Require Clean/Profile/Clean with the original 5% rule.
3. Compare at the same offered load. Require at least 15% SLO-goodput gain or
   a meaningful main-latency gain at comparable goodput without a material
   regression in other SLOs. Do not promote based on kernel overlap alone.
4. Use three independent Native starts on the matching prompt cohort for a
   core confirmation. Report every start. Use N512 or a sustained arrival
   window to distinguish arrival-limited completion, drain, and queue drift.

If no development candidate meets the promotion gate, confirm the leading
correct candidate and the strongest Native arms at high offered load. A
negative result applies only to these configurations. A profile or
implementation failure alone is not performance NO-GO evidence.
