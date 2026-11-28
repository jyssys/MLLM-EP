# Direction A — Whole-expert compute split

**Verdict `NO_GO_INCREMENTAL` for the tested Qwen3-30B-A3B runtime.** Splitting the busiest complete experts across P and D did little for the local MoE critical path and lost to an equal-work whole-token split.

Two H200s held the same original BF16 weights for the selected layer. The 10–50% sweep chose that fraction of the 128 expert IDs by the observed router assignment counts. For each chosen expert, D executed every original assignment. P kept all other assignments. The physical comparison includes packing, both peer transfers, both fused expert kernels, and P-side assembly. The measured query grid spans 128 to 16,384 rows. These figures describe one layer.

| 16K query | Chosen experts | Original route work on D | Unique input rows copied to D | Round trip | Native / A / same-work token p50 |
|---|---:|---:|---:|---:|---:|
| Fixed document | 13 | 33.2% | 79.4% | 107.36 MB | 2.684 / 2.687 / 2.041 ms |
| Natural document | 26 | 44.7% | 85.5% | 115.64 MB | 2.679 / 2.602 / 1.800 ms |

The corresponding whole-token controls needed 44.98 MB and 60.48 MB. A spent 31.6% and 44.5% more time than those controls, respectively. Top-eight routing spreads busy expert assignments across many different tokens, so the whole-expert split copies more unique activations for comparable work. The fixed and natural 16K cases could execute zero measured A arms within a hypothetical 1 ms D budget under the observed p95 D enclosure. Every original top-eight assignment remained owned exactly once. Live decode protection and task quality are **NOT_RUN** for A.

## A1 local serial control on P

The one-H200 follow-up reused the original activation, token/expert IDs and router weights from the A sweep. It verified each of the five whole-expert ownership plans, and ran both groups in order on the same P CUDA stream with the same resident layer weights. A0 and A1 are paired in this epoch. The table selects the original fastest A2 plan in each Q16K fixture and reports the original A2 separately.

| Q16K case | A0 monolithic | A1 full rows | A1 prepacked | A1 inline packing | Prior A2 peer split |
|---|---:|---:|---:|---:|---:|
| Fixed, 13 experts | 2.655 ms | 3.446 ms | 3.668 ms | 3.745 ms | 2.687 ms |
| Natural, 26 experts | 2.652 ms | 3.461 ms | 3.674 ms | 3.777 ms | 2.602 ms |

Serial full-row grouping costs about 30% before packing or transport on these two fixtures. Adding packing to the compact input variant adds 0.076 ms and 0.103 ms. Across all six Q8K/Q16K fixtures and 30 plans, inline-packed A1 was at least 33.6% slower than paired A0. All 90 local variants met the numerical gate, with maximum relative L2 0.002591. Replacing the serial executor with P/D overlap changes where the two groups run and introduces wire costs. The A1-to-A2 timing difference includes both effects.

[A1 machine-readable results and archived provenance](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_a1_local/summary.json) · [A1 raw and source receipts](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_a1_local/provenance.json)

[Shared physical method, correctness contract and reproduction](moe_pd_expert_split_physical.md) · [Measured assignment and payload distributions](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_assignment_and_transport_cost.png) · [D work by budget](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_useful_work_d_budget.png)
