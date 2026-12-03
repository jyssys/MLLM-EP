# Experiment closeout

Validation and resource restoration were verified on 2026-12-03 KST.

- CPU regression: 13 tests passed in the vLLM 0.32 CUDA 12.9 environment with GPUs masked.
- Raw recalculation: 140 measured cohorts matched their saved summaries. This includes 31 failed requests in the stock PCP queue-stall reproduction. None was dropped from the offered denominator.
- Workload provenance: 11 full Dense manifest SHA-256 values matched their public receipts. The full Hybrid prompts stay outside the Git payload. Its compact receipts preserve origin, arrival offsets and hashes.
- The old original checkout stayed on `flashvep/looped-pd-kv-profile-headroom-recovery` at `f4ecea59f36f620c69c4fef09c590bf790802cd9`. Its original Git index SHA-256 remained `f7a95e3cc14b412d68a0e9960f253073da8a47626614ca93e934156ebeeee198`. The English specification hash did not change.

## Approved burners

The shell wrapper used is `/home/esjung/vllm-ep/run_utilize.sh`. Each launch uses an explicit device mask. It restores the approved Qwen3-30B-A3B BF16 burner with a 108,000 s generation limit, not a new workload. Tested ownership and the physical device UUID before replacing any worker.

| GPUs | Lease start (KST) | Burner restart (KST) | Supervisor PID |
|---|---|---|---:|
| 0, 1 | 22:31:39.670 | 23:21:34.709 | 1993392 |
| 2, 3 | 22:35:24.320 | 23:18:35.992 | 1986005 |
| 4, 5, 6, 7 | 22:43:55.790 | 23:22:20.837 | 1995732 |

The worktree was created at 22:28:03 KST. Burner restoration was verified at 23:23:50 KST, about 56 minutes later. Total allocated research GPU time from release to burner restart was 5.665 GPU-hours. This includes experiment startup and intervals between runs. It is not kernel execution time.

| GPU | Approved burner worker session | Resident GPU Engine PID | Observed generation rounds | Generated tokens |
|---:|---:|---:|---:|---:|
| 0 | 1993646 | 1994285 | 14 | 458,752 |
| 1 | 1993647 | 1994292 | 13 | 425,984 |
| 2 | 1986343 | 1986786 | 45 | 1,474,560 |
| 3 | 1986344 | 1986778 | 45 | 1,474,560 |
| 4 | 1995801 | 1997142 | 5 | 163,840 |
| 5 | 1995802 | 1997122 | 4 | 131,072 |
| 6 | 1995803 | 1997133 | 4 | 131,072 |
| 7 | 1995804 | 1997150 | 4 | 131,072 |

All eight GPU engine processes matched the approved worker sessions. All eight workers logged completed generation rounds after restoration. The spot utilization was 100% on seven GPUs and 31% on GPU0 at the checked instant. The generation logs, not one utilization sample, establish that the approved workloads resumed.
