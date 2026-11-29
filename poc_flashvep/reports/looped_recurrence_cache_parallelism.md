# Huginn recurrence KV and two-GPU execution

The experiment uses Huginn-3.5B at `bb6621b65e90b6a4b9b29ef88dc83866d450470c`, BF16, fixed recurrence depth 32 and the checkpoint's original 4,096-token context. The first GPU executes the prelude and the first 16 recurrences. In the split arms, it sends the embedded input and the boundary latent to GPU 6. GPU 6 executes the remaining recurrences and coda. Transferred hidden payload and actual synchronization time are counted for each request step. Both stage-local KV caches persist for each request.

| Arm | Physical placement | Historical KV |
|---|---|---|
| L0 | Full execution on one H200 | Full logical recurrence planes |
| L1 | Split between H200s | Full planes local to the owning stage |
| L2 | One H200 | Keep a deepest-plane group for each half and optionally 64 recent rows for each other plane |
| L3 | Split between H200s | Same substitutions as L2 in the owning stage |

L2 and L3 run the original weights. During original prefill each recurrence sees its own current prompt rows. On later steps a non-anchor plane may borrow its older history from the deepest plane of its half. The approximation changes the input to subsequent recurrence operations. Native/W0/W64 are reported separately. The W64 probe stores recent rows as they are computed and does not replay prior recurrence steps, so it is an optimistic physical implementation of the storage policy. The published RIPE repair/replay path is a distinct comparator. [RIPE paper](https://arxiv.org/abs/2610.34436)

The exact and approximate variants use the same placement, context and RNG contract within each matched pair. Fixed16 exposures and independently overlapped multi-prompt prefill are separate measurements. The pipeline test shifts the cache only while its stage owns it and includes the entire critical path. A reduction in stored recurrence planes can reduce memory without changing the input embedding or latent bytes sent between the GPUs.

## Results

**NO_GO_INCREMENTAL.** The two-GPU hybrid saved memory and preserved its prefill pipeline output in this sample. With the strongest single-device arm it offered no E2E speedup. The W0 shortcut changed one generated sequence at 2,048 prompt tokens. W64 did not improve E2E.

| 2,048 / Fixed16, N4 | E2E median ms | Resident KV GiB | Peer bytes per request | Teacher NLL | Greedy match |
|---|---:|---:|---:|---:|---:|
| L0 full one GPU | 1,601.8 | 5.359 | 0 | 2.3244 | 4/4 |
| L1 full split | 1,609.7 | 5.359 | 43,570,560 | 2.3244 | 4/4 |
| L2 W0 | 1,589.9 | 0.487 | 0 | 2.3327 | 3/4 |
| L3 W0 | 1,596.4 | 0.487 | 43,570,560 | 2.3327 | 3/4 |
| L2 W64 | 1,731.3 | 0.638 | 0 | 2.3311 | 4/4 |
| L3 W64 | 1,744.5 | 0.638 | 43,570,560 | 2.3311 | 4/4 |

L3 W0 cut resident allocation 90.9% relative to L1. Its E2E was 0.8% faster than L1 and 0.4% slower than L2. Direct peer latency totaled 4.01 ms at 2,048 in both L1 and L3 W0. The four-prompt overlapping prefill pipeline took 1,421.5 ms in L1 and 1,405.8 ms in L3 W0, a 1.1% reduction. Both sent exactly 173,015,040 hidden-state bytes. With 1,024 rows the largest pipeline reduction was 1.4%. The original checkpoint and the exact wrapper produced bitwise identical logits in the short A/A witness, and L1 matched L0 on all 12 Fixed16 sequences.

For one 2,048-row sample, the recurrence-30 key/value cosines against recurrence 31 were 0.99997/0.99993. None of the eight K/V tensors at that earlier recurrence was identical in the sampled positions. The earliest recurrence showed 0.8212/0.5673. Four real LongBench source prompts were tested per geometry, preserving their trailing question segment under truncation. The teacher-forced reference NLL and sequence comparison are physical correctness probes. The experiment does not establish statistical quality noninferiority or workload-scale capacity gains.

Ouro, WaveFront-style self-speculation and the multi-GPU online scheduler are NOT_RUN after the physical result. HBM counter totals and capacity-scaled online throughput were also unmeasured. Exact loop placement leaves recurrence KV in its owning stage, so storage substitution alone leaves the communication edge unchanged.

[Recurrence-plane measurements](../disaggregated_hybrid_inference_discovery/figures/07_huginn_planes.png) · [KV and E2E comparison](../disaggregated_hybrid_inference_discovery/figures/08_huginn_composition.png)
