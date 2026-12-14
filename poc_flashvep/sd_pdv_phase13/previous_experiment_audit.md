# Previous experiment audit

The following findings constrain Phase XIII. They are historical evidence. Phase XIII does not rerun the motivation experiment.

| Phase | Revision | Decision |
|---|---|---|
| V | `589da794f3` | [Runtime study](../reports/sd_pdv_phase5_runtime_equalization_and_strong_baseline_summary.md): more Draft–Verify overlap did not compensate for a smaller Verify batch. |
| VI | `5daa0ab386` | [Physical study](../reports/sd_pdv_phase6_causal_motivation_and_dv_locality_summary.md): the 17.980 s qualified DV window was 99.3% kernel-active. Pure Draft took 2.802 s. Pure Verify took 13.517 s. These are not Phase XIII measurements. |
| VII | `586880a9aaf7` | [Worker allocation](../reports/sd_pdv_phase7_sd_aware_deployment_optimizer_summary.md): retain the existing worker allocator for future scaling. |
| VIII | `d6052a519e` | [Boundary analysis](../reports/sd_pdv_phase8_multifactor_dv_overhead_amplification_summary.md): the 32K Graph PV/D feature payload was about 1.342 GB. Most of the call overlapped other GPU work. Do not use that payload as native P/DV traffic. |
| IX | `e90b4e22dc` | [Scheduler](../reports/sd_pdv_phase9_speculation_aware_streaming_scheduler_summary.md): SASS changed execution decisions but did not improve goodput over S5 in the main comparison. |
| X | `443231eb7a` | [Joint K](../reports/sd_pdv_phase10_speculation_aware_worker_allocation_summary.md): the allocation-first oracle matched the joint oracle in 22/22 development cases. |
| XI | `cd363b2c02` | [Heterogeneous allocation](../reports/sd_pdv_phase11_capacity_oriented_heterogeneous_worker_allocation_summary.md): measured feasible 5-GPU LongBench loads reached 12 req/s for homogeneous P/DV and 10 req/s for HSWA. |
| XII | `492963c318` | [Overlap](../reports/sd_pdv_phase12_selective_intra_gpu_dv_overlap_summary.md): no default Native submission order in 188 qualified attempts reduced makespan by 10%. The best reduction was 6.08%. Do not resume intra-GPU overlap here. |

The isolated [PV/D Embedding Replication PoC](https://github.com/jyssys/MLLM-EP/commit/5207102c34330a7e319b3b94b3bbbd450a520a7d) is not a Phase XIII arm. It found local Draft embedding lookup in the existing split-device architecture. It did not test a new P/DV mechanism.
