# H100 environment and reproducibility record

The campaign started from project commit `f4ecea59f36f620c69c4fef09c590bf790802cd9`. It used an isolated worktree. The original project index initially had SHA-256 `f7a95e3cc14b412d68a0e9960f253073da8a47626614ca93e934156ebeeee198`. The frozen English specification has SHA-256 `d2e4b9ce3794438d79b05f4a95a06df1585d2e05707d94274abcdf57087574c7`.

## Devices

| GPU | GPU UUID | PCI bus | Initial burner session / engine PID | Experiment |
|---:|---|---|---|---|
| 0 | GPU-f217c8a0-1142-20f4-d84b-af29f3a47a0d | 43:00.0 | 1821377 / 1823193 | Hybrid A, then Dense E |
| 1 | GPU-a77f3471-67d4-20b0-9fab-e502d4de5adb | 48:00.0 | 1821378 / 1823180 | Hybrid A, then Dense E |
| 2 | GPU-24200107-8a7f-de46-1bc8-b81f8d3af13e | 4D:00.0 | 1821379 / 1823208 | Dense D |
| 3 | GPU-17488c15-2d4c-5d9e-d503-29b0d959a8a8 | 52:00.0 | 1821380 / 1823215 | Dense D |
| 4 | GPU-6076e2f2-5b63-3761-5586-56ceb7df8139 | 83:00.0 | 1821381 / 1823349 | PCP C |
| 5 | GPU-a1a1cfcf-93a1-3544-9a5e-e58144b68730 | 88:00.0 | 1821382 / 1823194 | PCP C |
| 6 | GPU-e3f3998e-0f1a-e94a-b97c-4abb0e8c2c28 | 8D:00.0 | 1821383 / 1823173 | PCP C |
| 7 | GPU-4cc26b88-19fc-1988-f9e0-17858aa7a99b | 92:00.0 | 1821384 / 1823201 | PCP C |

Each device is an NVIDIA H100 80GB HBM3 with 81,559 MiB reported capacity. All GPU–GPU pairs report `NV18`. GPUs 0–3 have CPU affinity 0–95 on NUMA node 0. GPUs 4–7 have CPU affinity 96–191 on NUMA node 1. The driver is 570.211.01. This campaign did not change the driver, system permissions, or GPU clocks.

The approved burner supervisor was PID 1821288. The launcher uses the original Qwen3-30B-A3B, BF16, a 108,000 s generation duration, and one worker per GPU. `run_utilize.sh` has SHA-256 `1bf515b344fa075abc233370cef9d4cf7d5585c54118e38ecfecd36461785fec`. Its installed default mask is 2,3,6,7. All-eight startup therefore requires an explicit mask. Resource operations checked OS user ownership, GPU UUID and worker session before stopping approved workers. No unrelated process or shared-memory data was removed.

Resource lease start, Unix wall-clock seconds:

| GPU group | Lease start |
|---|---:|
| 0,1 | 1796304699.6705108 |
| 2,3 | 1796304924.3196747 |
| 4,5,6,7 | 1796305435.7903683 |

The screening runs can overlap. PCP used the NUMA 1 CPU set. Native transport and CPU contention were not eliminated by the disjoint GPU assignment alone.

## Runtime and models

| Path | Runtime | Checkpoint |
|---|---|---|
| Dense and initial Hybrid | vLLM `0.26.0+cu129`, Torch `2.11.0+cu129`, Transformers `5.16.1`, FlashInfer `0.6.14`, NIXL `1.4.1` | Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`; Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Native PCP and newer Hybrid check | vLLM `0.32.0+cu129`, Torch `2.13.0+cu129`, official TorchCodec `0.15.0+cu129`, NIXL CUDA 12 backend | See [PCP](pcp/README.md) and [Hybrid](hybrid/README.md) receipts |

The installed 0.26 wheel metadata specifies SHA-256 `7632856147650da3ed8d1652b1b05ffaadcc62ea8e910fdaa6f8ce055b201ebf`. The local Python is 3.14.6. The 0.32 release used a separate virtual environment. SGLang and Mooncake were not used in the measured lanes. The [support audit](../reports/pd_prefill_acceleration_support_prior_art_audit.md) distinguishes released source support from execution on this server.

Nsight Systems 2024.6.2.225 was present. `nsys status --environment` reported unavailable CPU sampling and kernel paranoid level 4. This result does not establish whether CUDA-only tracing works. A host interval or a connector statistic is not a GPU-exclusive duration.

The Notion archive returned `NOT_FOUND` with the connected workspace. The report uses the immutable GitHub reports listed in the English specification as the fallback.
