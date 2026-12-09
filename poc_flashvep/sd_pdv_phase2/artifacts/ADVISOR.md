# SD-PDV Phase II — Advisor Brief

**Do not switch the main research track to SD-PDV yet.** The runtime question is resolved for the tested greedy configurations. The new placements did not beat the strongest Native SD baseline in the independent confirmation.

- **Real implementations.** Independent Draft, EAGLE3, and DFlash each ran PV/D and PD/V in online serving on two H100 GPUs. Each split configuration matched all 48 of its capped batch-invariant AR references. DFlash also matched the baseline token sequences across all 24 confirmation arms. These tests do not establish stochastic equivalence.
- **Different physical regimes exist.** In 32K short-answer QA, DFlash Target Prefill used 80.75% of the qualified kernel-active GPU-time. In 1K/512 at 0.38 req/s, Target Verify used 78.41%. These are two configurations, not one time breakdown.
- **Coexistence has a cost.** In fixed Native Independent Draft replay, Prefill latency rose 1.56× with Draft. Verify latency rose 1.49× with Draft. Separate Prefill and Verify calls each took about 2× as long when colocated. The test includes GPU context scheduling. It does not isolate hardware contention.
- **A latency win is not an overall win.** In the 1K/512 held-out condition, PV/D reduced TTFT p95 by 46.03% against P/DV, but TPOT p95 rose 6.01%. Both met the SLO on all 384 requests per placement. On the natural-EOS workload, PV/D delivered 40.71% less SLO goodput than P/DV. Changes are medians across paired starts.
- **Load changes which existing placement wins.** On the same 128 development prompts, P/DV had lower E2E p95 than Agg at 0.90 req/s (4.67 vs. 5.29 s). Agg had lower E2E p95 at 6.0 req/s (4.56 vs. 5.86 s). Both met all 128 SLOs at both loads. This comparison does not establish a crossover among the new split placements.
- **A communication optimization is not a speedup.** EAGLE3 used 25.19% fewer measured peer bytes per committed token when it omitted the redundant final Target state. All 48 output token sequences matched. Both profiles qualified. The latency did not improve in this comparison.
- **Next controlled test.** Overlap Draft and Verify from different requests without duplicating Target weights. Compare against tuned Agg SD and Native P/DV on long open-loop runs before claiming a placement advantage.

[Korean report](../../reports/sd_pdv_phase2_runtime_and_motivation_summary.md) · [English figures](figures/) · [Measured timeline](figures/device_timeline.html)
