# Independent P, D and aggregated service measurements

P calibration submits the same real LongBench token prefixes with an internal one-token output under a finite open-loop backlog. Independent Decode first generates the actual remote KV on P, then measures the D burst through the isolated SSE reader. D timing includes the physical NIXL pull and drain. Raw throughput is a finite-service reference. A D burst qualifies for a Decode SLO point only when its measured request-level attainment supports it.

## Initial Qwen3-8B controls at the common 48 GiB calibration byte budget

| Arm | 4K requests/s | 16K requests/s |
|---|---:|---:|
| Standalone P AR | 9.853 | 1.974 |
| Standalone P EAGLE3 K3 | 9.477 | 1.901 |
| Standalone P DFlash B16 | 9.462 | 1.902 |
| Aggregated DP2 AR, Fixed128 | 13.498 | 3.165 |
| Aggregated DP2 EAGLE3 K3, Fixed128 | 14.821 | 3.347 |
| Aggregated DP2 DFlash B16, Fixed128 | 13.545 | 3.229 |

P-only EAGLE3 and DFlash reduced the finite-rate reference by 3.7–4.0% across the two lengths. Both speculative DP2 arms completed more requests per second than DP2 AR at the same offered rates, with 0–10 of 64 requests meeting the absolute Decode SLO across the saturated cells.

| Native D, Fixed128 | AR output tokens/s | EAGLE3 K3 output tokens/s | DFlash B16 output tokens/s | Decode SLO pass AR / EAGLE3 / DFlash |
|---|---:|---:|---:|---:|
| 4K, B1 | 186.6 | 280.7 | 385.7 | 1 / 1 / 1 of 1 |
| 4K, B8 | 1,109.5 | 1,697.6 | 1,828.1 | 8 / 8 / 7 of 8 |
| 4K, B32 | 2,634.4 | 2,163.4 | 2,680.6 | 22 / 0 / 0 of 32 |
| 16K, B1 | 161.3 | 207.6 | 222.6 | 1 / 1 / 1 of 1 |
| 16K, B8 | 685.2 | 862.8 | 392.8 | 6 / 7 / 6 of 8 |
| 16K, B16 | 888.0 | 1,157.3 | 1,072.1 | 9 / 6 / 1 of 16 |

In the 4K B1 witness, output rates increased 50.4% with EAGLE3 and 106.7% with DFlash. Observed ITL p99 moved from 5.54 ms to 10.77 and 8.56 ms. In the 4K B32 burst, observed ITL p99 was 14.00 ms for AR, 42.08 ms for EAGLE3, and 43.92 ms for DFlash. A single submitted burst per cell captures finite service and remains sensitive to the slowest completion.

The initial 16K B32 attempts tried to hold 32,768 source pages at once. The largest measured source allocation held 21,845 pages. The NIXL source logs recorded 13, 14 and 16 lease expirations for AR, EAGLE3 and DFlash. Those B32 attempts are `DIAGNOSTIC`. The updated guard checks both physical page budgets, including D output and draft lookahead, before staging KV. The 16K B16 rerun completes 16/16 in each arm with zero source lease expirations. At B16, EAGLE3 and DFlash lower TPOT p95 from 15.50 ms to 10.68 and 10.29 ms. Observed ITL p99 rises from 33.26 to 48.00 and 45.78 ms. These finite D bursts illustrate higher throughput with worse stall and request-level Decode attainment.

## Frozen operating controls

The 16K offered rate of 1.85 QPS is 93.7% of the observed AR standalone P reference and 97.3% of either learned-speculation P reference. The 2.60-QPS trace exceeds all three P references and is a finite overload test. For 4K the preregistered shared 5.912 and 8.868 QPS points use 60% and 90% of the AR standalone P reference. Absolute comparisons keep these rates constant across all placements and drafters.

Independent N32 GSM8K calibrations choose a common EAGLE3 budget. K3 achieves 32/32 and 31/32 Decode SLO in Agg and PD, with E2E p95 of 711 and 746 ms. K5 achieves 32/32 in both, with 721 and 781 ms. Both meet the budget-selection floor of 31/32 in each placement. K3 has lower geometric mean E2E p95. The DFlash checkpoint retains its trained block16.

## Qwen3-30B-A3B stage calibration

At the same 16K input and finite N64 backlog, standalone MoE P completes 2.491/2.432/2.429 requests/s for AR/EAGLE3/DFlash. The learned drafters reduce the P reference by 2.36% and 2.50%. The paired near-capacity cell uses 2.3414 QPS, or 94.0% of the AR reference and about 96.3–96.4% of the speculative P references. The unchanged 1.85-QPS cell is about 74.3% of MoE AR capacity and 93.7% of Dense AR capacity.

In a separated N24 MoE 16K/128 calibration, EAGLE3 K1 and K3 both pass 23/24 absolute Decode SLO within PD. Their Agg joint counts are 9 and 8. K1 reduces E2E p95 from 3.363 to 2.721 s in Agg and 2.747 to 2.329 s in PD. The fixed selection rule picks K1 for the separate two-load N128 replay. [Selection and reproduction](../pd_sd_composability_discovery/README.md)
