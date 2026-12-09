# SD-PDV: what the two-GPU discovery established

**Decision: Hold the transition.** Native experiments show a workload-dependent latency trade-off. They do not yet establish a better three-stage placement.

**What changed.** Speculative decoding adds draft work and target verification to the decode worker. Target prefill and verification can share the same target weights and KV state. Native P/DV replications instead carry target state across GPUs. Matching draft settings also caused draft setup on the prefill producer.

**The strongest online result is a trade-off, not a win.** With EAGLE3 at 16K/128, P/DV reduced TPOT p95 by 80.89% across three paired N128 starts. TTFT p95 rose by 7.24×. SLO goodput fell by 14.00%. At 1K/512, both placements met the SLO for all 384 requests. Agg had lower TTFT and TPOT. P/DV had lower burst-gap p99.

**Draft workload can be substantial.** An independent-Draft capture attributed 52.44% of kernel-active time to drafting and draft setup. This is a diagnostic result. The capture did not pass the observer gate. A separate fixed-work replay did pass its completion checks. Colocated prefill raised draft request p95 from 53.22 to 66.25 ms with model residency unchanged.

**Acceptance and placement are different questions.** In held-out DFlash K15 requests at the same 1K/512 shape, the low-acceptance group proposed 8.057 drafts per committed token. The high group proposed 2.323. These are observed groups, not predictions. This comparison does not prove a different optimal placement.

**The open experiment.** The official MineDraft batch completed offline, but its HTTP path failed during warm-up. The PD/V runtime remains unimplemented. First qualify one online separated-Draft arm on the same model and the same two GPUs. Then test whether target KV locality and cross-request overlap can offset contention and synchronization cost.

Start with [Figure 7](artifacts/figures/fig7_placement.pdf) for the repeated Native comparison. Use [Figure 3](artifacts/figures/fig3_interference.pdf) for the controlled replay. Figure 2 labels unqualified device timings as diagnostic.
