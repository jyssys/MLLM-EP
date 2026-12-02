# Crossover replication and decode stalls

## Why the earlier feasibility crossover disappeared

The archived DFlash K15 replay holds 16K inputs, 128 outputs, 3.70 offered req/s and the same set of four H200s. The original four 30 s blocks alternate lower and higher yield. The second replay keeps all 437 arrival offsets and reverses the strata. Both replays use packed 3P1D and the phase-aware DP4 reference. [Original experiment and raw evidence](sd_fixed_k_temporal_motivation.md)

| Replay | 3P1D failures by block | 3P1D HTTP outstanding at block edge | 3P1D maximum delivered gap | Absolute E2E winners |
|---|---|---|---:|---|
| Low → high → low → high | 9, 0, 7, 0 | 0, 5, 4, 5 | 63.73 ms | DP4, 3P1D, DP4, 3P1D |
| High → low → high → low | 1, 4, 1, 2 | 0, 5, 4, 5 | 38.99 ms | 3P1D in all four |

All 24 failures across the two replays come from delivery gaps. TPOT stays under 33 ms on those requests. The forward low-yield blocks have 104/113 and 99/106 passes. Their Wilson 95% intervals are 85.6–95.8% and 87.0–96.8%. The reverse low-yield blocks have 122/126 and 90/92. Their intervals are 92.1–98.8% and 92.4–99.4%. The 95% decision boundary falls in these intervals.

The producer-HTTP, decoder-before-first, and delivering request counts at every phase boundary agree between the two replays. Within the failed gaps the median number of other delivering streams on D is one in the forward trace and zero in reverse. A separate native D submission falls within seven of 16 forward gaps and four of eight reverse gaps. This establishes sensitivity to sparse stall events and rejects a simple explanation based on the count of carried requests at each boundary. The archived client clocks cannot isolate engine stalls, GPU interference, or client delivery latency. The follow-up retirement replay collects the direct engine clock for that distinction.

## Independent packed 3P1D replay and engine clock

The same DFlash K15 contract and frozen 437-request traces ran in newly started four-GPU serving processes. The forward clean replay passes the 95% absolute decode gate in all four strata. The reverse clean replay misses on both lower-yield strata. This is the inverse of which order reproduced the feasibility effect in the earlier pair. The measured state at each boundary again has 0, 5, 4, and 5 previously offered HTTP requests in flight.

| Restart order | Absolute decode passes by stratum | Maximum positive delivery gap | Clean aggregate passes |
|---|---|---:|---:|
| Low → high → low → high | 108/113, 124/126, 103/106, 92/92 | 39.66 ms | 427/437 |
| High → low → high → low | 113/113, 115/126, 104/106, 85/92 | 48.62 ms | 417/437 |

Phase-aware DP4 passes 433/437 in both independent restarts. Its 3.587 and 3.584 joint req/s exceed the 3P1D values of 3.534 and 3.450. The 3P1D arm is faster on E2E in all eight unfiltered strata. All four forward strata keep 3P1D as the absolute-feasible E2E leader. The reverse alternates between 3P1D on higher-yield requests and DP4 on lower-yield requests. Meanwhile the observed 3P1D request-weighted mean yield stays between 2.04 and 2.09 in the lower strata and 2.97 and 3.06 in the higher strata across both orders. The separation is reproducible. The architecture crossover is conditional on tail eligibility. Positive-gap p99 for 3P1D runs at 27.4–28.8 ms across the eight phases, versus 12.5–14.9 ms for DP4. These phases fail the strict relative protection gate.

The separate native retirement replay records 34 request-level delivery misses across the two orders. Its largest guarded shift is 1.42%. Joining each worst client gap to the matching token indices on the engine clock shows eight gaps over 34 ms between those engine commits. For the other 26, additional delay after engine retirement pushes the client gap past 34 ms. The eight matched engine stalls retire at one or three active decoders. A native cap of four concurrent sequences would still permit all eight observed geometries. The joined clocks leave the HTTP server, socket transport, and client event loop unresolved. The post-retirement contribution demonstrates how client-tail eligibility can change even when carry counts stay fixed.

Scheduler samples add detail to the identical HTTP carry counts. The last D samples before 30 s show one waiting and zero running requests in the forward replay, and one running and zero waiting requests in reverse. The last samples before 60 s show one waiting in both. The reverse sample includes a remote-KV wait and one running decoder. These samples are 0.39–0.93 s before their boundaries, so they support a state difference within the sampling interval rather than an instantaneous boundary count.

## New fixed-output screen

At 2.788 offered and 2.386 realized req/s in the new matched 8–16K, fixed-256 cohort, DFlash K15 separates the repository and document workloads. Phase-aware DP4 observes 2.248 versus 1.937 accepted-plus-seed tokens per round. The corresponding packed 3P1D values are 2.196 and 1.925. All four arms satisfy the absolute SLO at this one point.

| Held-out stratum | DP4 phase128 E2E p95 | 3P1D E2E p95 | 3P1D minus DP4 paired 95% interval |
|---|---:|---:|---:|
| GovReport | 2.181 s | 2.024 s | −291 to −2 ms |
| Repository issues | 1.898 s | 2.008 s | −62 to +292 ms |

This is a latency rank reversal in the point estimates of one architecture pair. The code cohort interval contains zero. The strict relative positive-gap requirement also separates these arms. Fixed chunk configurations, other PD allocations, and independent arrival traces are needed to qualify the result against stronger references.

The completed screen identifies 2P2D as the 256-output E2E leader on both sets, at 1.798 s for documents and 1.742 s for repository issues. It passes for all 256 requests across the two separate cohorts. The pairwise reversal therefore does not survive the stronger 256-output reference.

At 512 outputs and 1.193 realized req/s the strongest measured feasible configuration changes from 2P2D on documents to DP4 phase128 on repository issues. Both architectures pass 128/128 on each stratum. The gap is about 182 ms in favor of 2P2D for documents and 93 ms in favor of DP4 for repository issues. Paired arrival-block intervals for DP4 minus 2P2D are −19 to +425 ms and −277 to +188 ms. The matched four-arm difference in the gap is 275 ms, with a 95% interval of −17 to +556 ms. Joint goodput changes by at most 0.005 req/s between these two placements. This operating point qualifies for independent replication of the sign, with no 10% gain established. [Full static screen](sd_architecture_capacity_boundary.md)

## Fixed-512 independent confirmation

Each row below uses two restarted four-GPU engines with K15 pinned. The original offsets are replayed with the high-yield cohort first. The independent seed changes the open-loop offsets and sets a similar realized rate. Its commanded rate is 1.198 req/s versus 1.394 for the original offsets. All layouts shown pass the absolute decode gate.

| Replay and group | 2P2D E2E p95 | DP4 phase128 E2E p95 | DP minus PD paired 95% interval |
|---|---:|---:|---:|
| Original offsets, documents | 2.805 s | 3.023 s | −28 to +321 ms |
| Original offsets, repository issues | 2.807 s | 2.687 s | −240 to +179 ms |
| Second arrival seed, documents | 3.009 s | 3.322 s | +178 to +589 ms |
| Second arrival seed, repository issues | 2.887 s | 2.963 s | −70 to +426 ms |

The point rank reversal recurs under the original offsets in separate serving processes. With the second arrival seed, 2P2D is faster in both groups. The high-yield p95 intervals cross zero in both repeats. Clean native accepted-plus-seed means stay near 1.93–1.94 on documents and 2.43–2.50 on repository issues. The positive high-yield latency direction for DP4 depends on the original arrivals. These runs qualify as a conditional controlled observation.

## Counterbalanced conversation and document replays

Four placements serve 4,388 of 4,388 requests at 2.019 offered req/s, with fixed 512-token outputs and independent original 8–16K prompts. The fresh document and conversation cases have 192 requests per placement and matched offsets. The continuous cases change only registered prompt groups at 30 s edges. Forward and reverse share 225 offsets, while the independent permuted case contains 263 arrivals. All continuous cases retain in-flight work across their internal edges. Every evaluated prompt is distinct within its case.

| Replay | Realized req/s | E2E p95 lead | Lead E2E p95 | Decode passes in lead | Goodput lead |
|---|---:|---|---:|---:|---|
| Forward | 1.880 | 2P2D | 3.018 s | 219/225 | 1P3D, 1.811 req/s |
| Reverse | 1.880 | 2P2D | 2.999 s | 224/225 | DP4 phase64, 1.859 req/s |
| Permuted | 2.197 | 2P2D | 3.031 s | 263/263 | 2P2D, 2.154 req/s |
| Fresh GovReport | 1.903 | 2P2D | 2.999 s | 192/192 | 2P2D, 1.869 req/s |
| Fresh WildChat | 1.903 | 2P2D | 3.039 s | 192/192 | DP4 phase64, 1.872 req/s |

2P2D is the fastest feasible arm on ten of the twelve continuous 30 s phases. One phase favors 1P3D and one has no feasible layout. In the fresh cases, 2P2D's native round proxy increases from 2.019 to 2.384. The E2E leader remains 2P2D. The best high-yield goodput advantage over 2P2D is 0.0074 req/s. Both fresh 3P1D cases miss the absolute gate, at 167/192 and 177/192. These controls reproduce the workload-dependent yield and stall response. They add no reproducible Agg versus PD rank reversal at this boundary.
