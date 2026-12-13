# Evaluation contract

The common runtime uses BF16, Native CUDA Graph and Chunked Prefill. It has
APC off, 8,192 batched tokens, a 32-sequence cap, and 24 GiB worker KV budgets.
Stage-specific changes to the token budget are not allowed. The native
benchmark records the model revisions, version, physical devices, and
command for each worker.

## Development and selection

Use a matched trace to cross K with worker counts. Short runs identify
conditions for evaluation. They do not establish sustained capacity.
An offline measured-candidate oracle can use those outcomes. It is not an
online selector. A fixed-K oracle is evaluated for each K separately. The
direct reference uses DFlash K15 or EAGLE3 K5. The fixed-ratio reference
uses the smaller half of the devices for Prefill. Use the identical
qualified candidates and training budget for C7 and C8.

History A contains controlled calibration. History B contains earlier online
cohorts and eligible Native Phase IX development cohorts. History C uses the
previous source-document split. The final fit checks the source documents and
prompt hashes against every new held-out input. A history source is not a
runtime control. Evaluate equal-size source samples and full source sets
separately.

## Serving

The main SLO uses TTFT ≤ 2 s, TPOT ≤ 10 ms/token, and positive burst-gap p95
≤ 100 ms per request. The alternative development analysis uses 20 ms/token.
Require normal completion and E2E ≤ 5 s + 33 ms times the allowed output
length. The minimum joint attainment is 90% of all offered requests. The
conventional comparison uses 5 s, 33 ms/token, and 150 ms. Use each threshold
on the same request-level vector. Do not multiply independently computed
pass fractions.

Goodput uses the first scheduled arrival through the last completion as its
time denominator. Check TTFT p95, E2E p95, and committed-token throughput
against a 5% regression guard before promoting a gain. Replay the locked
trace. Use independent process starts for repeats. Keep at least about 180
seconds of arrivals in the representative sustained case.

Run the same physical arm once per registered start if several policies
choose it. This is evidence of an identical choice, not an independent
comparison between equivalent policies. Measure paired differences on
the same request trace. Bootstrap source documents within each start.
Report start-to-start variation separately. The candidate oracle can only
rank configurations with a measured and eligible result.

Use a separate Batch-invariant Greedy check before including a candidate.
Compare the entire token sequence with Target AR at the same TP degree.
Keep earlier correctness holds unless a strong independent recheck resolves
them. A candidate with no qualifying run remains unmeasured, not a slow arm.
Batch-invariant parity does not prove stochastic exactness.

## Physical and external evidence

A GPU profile is qualified only after output, clock, and observer checks.
Use the pinned 5% observer and Clean-to-clean drift thresholds. A clean
serving cohort can remain valid when its associated physical profile does not.
Keep deployment comparisons separate from external smoke tests. Do not
rank an external model against the common model if the checkpoints,
precision, runtime, GPU budget, or request contracts differ.
