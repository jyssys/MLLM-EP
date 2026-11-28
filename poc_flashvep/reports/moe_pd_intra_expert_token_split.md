# Direction B — Within-expert token row split

**Verdict `NO_GO_INCREMENTAL` for the tested Qwen3-30B-A3B runtime.** The 40%-assignment arm shortened the isolated expert path at 16K queries. Part of that gain vanished when common block work was added, and the equal-route whole-token split was faster.

Each original token/expert assignment retained its routing weight and expert ID. P and D held identical original BF16 expert weights. The allocation selected rows from the observed busiest experts while retaining at least half of each expert's assigned rows on P. The 10–50% sweep targeted fractions of all original assignments. The physical timing starts with packing and includes both peer transfers and join.

| 16K query | Experts active on both devices | Unique input rows copied to D | Round trip | Native / B / equal-work token p50 |
|---|---:|---:|---:|---:|
| Fixed document | 57 | 8,826 | 72.87 MB | 2.684 / 2.384 / 1.862 ms |
| Natural document | 65 | 8,883 | 73.34 MB | 2.679 / 2.370 / 1.859 ms |

The equal-work token control copied 6,554 input rows and moved 54.11 MB round trip. B improved Native's isolated expert path 11.2–11.5% and was 27.5–28.0% slower than that token control. Adding only the measured common attention, output projection and post-attention normalization brought the optimistic block estimate to 4.6–4.8%. The separate warmed selection time was 0.454–0.466 ms, exceeding the 0.300–0.309 ms isolated kernel saving. B completed 26,215 original assignments within a hypothetical 1 ms measured D enclosure in both large fixtures. This establishes a physical work quantum while leaving future D slack and Decode admission unmeasured. Full-model throughput, live TPOT/ITL, and task quality are **NOT_RUN** for B.

[Shared physical method, correctness contract and reproduction](moe_pd_expert_split_physical.md) · [Measured assignment and payload distributions](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_assignment_and_transport_cost.png) · [D work by budget](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_useful_work_d_budget.png)
