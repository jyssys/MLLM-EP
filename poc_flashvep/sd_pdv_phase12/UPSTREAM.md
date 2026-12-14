# Phase XII upstream and scope audit

The public artifacts below inform the mechanism comparison. Phase XII does not
rank a prior system against a different model, hardware budget, or service contract.
It does not reinterpret a runtime hold as a performance loss.

| Work | Verified mechanism | Relation to Phase XII |
|---|---|---|
| [MineDraft paper](https://arxiv.org/html/2603.18016v2) and [official code](https://github.com/electron-shaders/MineDraft) | Two request batches alternate between Draft and Verify. The pipeline assigns Draft and Target to separate devices. TETRIS addresses request flow in the pipeline. | The independent-batch dependency pattern is shared. Phase XII tests contention with both stages on the same resident-KV GPU. |
| [SpecStream v2](https://arxiv.org/pdf/2609.33184v2), §§4.1–4.3, 5 | CPU/GPU KV tiering and chunked Target verification create transfer gaps. The Draft uses GPU and CPU attention. MPS and CUDA IPC allow separate processes to share GPU resources. It predicts the next prefix of the same request and discards candidates when the prefix differs. | Same-GPU overlap and Target-priority scheduling are not new. Phase XII tests different requests with complete HBM-resident KV. It does not induce transfer gaps or guess an uncommitted prefix. |
| [DPara](https://arxiv.org/html/2609.27396v1), §4.3.2 and Appendix D.4 | DPara-single places verification and backbone precomputation on two CUDA streams in one graph. It computes multiple candidate representations for the same request and selects a branch after verification. | A single process, one GPU, two streams, and a shared graph do not establish novelty. Phase XII tests independent ready groups without a trained branch predictor. |
| [NebulaSD](https://arxiv.org/abs/2609.29364) | Independent Draft and Target pools can form different batches and route across workers. | Separate resource pools solve a different placement problem. Compare the batch construction costs before making any novelty claim about ready queues. |
| [StarSD](https://github.com/NICE-HKU/StarSD) | A shared Draft serves multiple Targets. | Prior reproduction only. Shared ownership does not prove merged Draft batches. |
| [SwiftSpec](https://arxiv.org/abs/2506.11309) and [official code](https://github.com/ByteDance-Seed/SwiftSpec) | Tree execution overlaps Draft and Target work across separate TP groups. | An official single-query benchmark is not a sustained online serving comparison. |
| [SPECTRE PR](https://github.com/sgl-project/sglang/pull/22272) | A remote model that also serves its own workload supplies draft tokens. | Main and secondary services need separate accounting. The retained PR is not an installed, qualified Phase XII baseline. |

The SpecStream v2 paper describes its mechanism, evaluation, and SGLang-based
baseline. It does not identify a verifiable public SpecStream source checkout or
pin a public SpecStream runtime version. The arXiv entry, paper, and repository
search did not locate an official public implementation on 2026-12-14.
This finding does not imply that no private implementation exists.

For prior qualified TP results and official reproduction failures, see
[Phase XI](../reports/sd_pdv_phase11_capacity_oriented_heterogeneous_worker_allocation_summary.md)
and its [baseline audit](../sd_pdv_phase11/UPSTREAM.md). Keep Agg+TP and PV/D+TP
as reference arms only unless a Phase XII comparison runs with a matched contract.

The [CUDA stream guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)
distinguishes a scheduling hint from preemption. The [CUDA 12.8 Green Context guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)
distinguishes a disjoint SM resource descriptor from guaranteed kernel overlap.
