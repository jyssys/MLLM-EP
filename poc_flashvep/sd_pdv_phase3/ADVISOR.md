# SD-PDV Phase III: overlap works, but serving did not improve

**Decision: runtime PASS; no switch to SD-PDV on the measured evidence.**
The single-weight pipeline did not beat the strongest measured baselines on
two H100s. Keep this decision within the tested models, workloads, and runtime.

## What the experiment established

- **One Target, real overlap.** Target Prefill and Verification share one
  weight allocation and one persistent KV cache. Draft has its own GPU and
  cache. Qualified K5 traces show Draft and Verify kernels from different
  requests running at the same time. The ring path overlaps for 73.70 ms in
  11.975 s (0.615%). Snapshot and fixed paths also overlap, at 1.72% and
  0.71% of their respective windows.
- **Draft can be a large workload.** Independent Draft K8 uses 58.16% of
  exclusive GPU kernel-active time in a qualified Agg SD window at
  1.10 requests/s. K12's 69.24% is diagnostic. It misses the 5% observer gate.
- **A positive result for Native SD+PD.** In a separate DFlash K15
  natural-EOS run at 3.60 requests/s, Native P/DV reaches 64/64 SLO requests.
  Agg SD reaches 47/64. Native P/DV has lower TPOT and higher TTFT.
  The new default PV/D reaches 6/64. Verify-priority PV/D reaches 9/64.

## What did not transfer to online serving

| Matched N512 input/output and load | Single-weight PV/D | Strong native reference |
|---|---:|---:|
| Independent K5, 4K/256, 4.50 requests/s | 0/512 meet SLO | Native PD AR: 464/512 |
| Independent K8, 1K/512, 5.50 requests/s | 6/512 meet SLO | Agg SD DP2: 512/512 |

All requests in these comparisons complete. K5 PV/D delivers 735.79
committed tokens/s versus 1,068.13 for Native PD AR. K8 PV/D delivers 2,199.41
versus 2,656.66 for Agg SD. At low load, PV/D can shorten TTFT and still lose
on TPOT and the joint SLO.

**Why this differs from TTS-PDV.** SD Verify commits the Target's own state
every round. A request cannot start its next Draft before that commit.
Independent requests can overlap, but the observed overlap does not make up
for the slower request progress. Weight and KV locality remain real benefits.
They did not imply higher goodput here.

The correctness tests use greedy sampling. Physical overlap is qualified for
Independent Draft, not for EAGLE3 or DFlash. The fixed-work headroom calculation
is not an online speedup. See the [figures and timeline](FIGURES.md) and
[full online tables](artifacts/online_tables.md).
