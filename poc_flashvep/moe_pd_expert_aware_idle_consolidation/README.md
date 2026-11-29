# MoE-aware Idle Window Scheduling

The Primary study uses Native Qwen3-30B-A3B at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` on H200. The same checkpoints, trace receipts and GPU pair apply to Native and the Generic FIFO controls. The PDFs and official ELDR source are linked in the [prior-work report](../reports/moe_pd_expert_aware_prior_work.md).

## Reproduce the hardware runs

Use the existing workstation layout with this worktree beside `mllm_epd_runtime_env`, `h200_moe_idle_runs`, `h200_moe_protected_runs` and `h200_resource_pd_runs`. The run scripts lease physical GPU5/6 via the existing epoch supervisor. The pinned original NIXL READ observer is `h200_moe_idle_runs/nixl_ready_d76e9785.py`. Its SHA256 and the frozen workload digests are recorded in the run receipts.

From the worktree, prepare a fresh raw directory. The selectors use independent physical H200 epochs. Run them sequentially because the supervisor holds the host burner token until it restores the approved GPUs.

```bash
source_dir=../h200_moe_protected_runs/frozen
raw=../h200_moe_expert_aware_runs
py=../mllm_epd_runtime_env/bin/python
pkg=poc_flashvep.moe_pd_expert_aware_idle_consolidation
dir=poc_flashvep/moe_pd_expert_aware_idle_consolidation
prior_pkg=poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery

mkdir -p "$raw"
"$py" -m "$pkg.prepare_online" "$source_dir/16384x16-n128-s20261130.json" "$raw/outputs"
bash "$prior_pkg/run_protected_confirmation.sh" "$raw/recovery" ../h200_resource_pd_runs \
  ../mllm_epd_runtime_env ../h200_moe_idle_runs/frozen/16384x16-n24.json \
  "$source_dir/16384x16-n128-s20261130.json" 28145 split fifo ABA 3.215:fixed 2.314:fixed

for arm in clean ready cupti persistence; do
  bash "$dir/run_online.sh" "$arm" 28170
done

bash "$dir/run_physical.sh" prefill-clean
bash "$dir/run_physical.sh" routed-profiles
"$py" -m "$pkg.grouping" "$raw/routed-profiles/measure/route_signatures.npz" "$raw/matched_groups.json"
bash "$dir/run_physical.sh" matched-clean
bash "$dir/run_physical.sh" matched-route-audit
bash "$dir/run_physical.sh" operator-audit
"$py" -m "$pkg.causal_replay" "$raw/routed-profiles/measure" "$raw/causal_replay.json" \
  --hardware-groups "$raw/causal_groups.json"
bash "$dir/run_physical.sh" causal-clean

for arm in p8192 p16384 decode; do
  bash "$dir/run_references.sh" "$arm" 28181
done
for arm in packed dp2 ep2 tp2; do
  bash "$dir/run_aggregate.sh" "$arm" 28192
done
bash "$prior_pkg/run_protected_confirmation.sh" "$raw/natural-confirm" ../h200_resource_pd_runs \
  ../mllm_epd_runtime_env ../h200_moe_idle_runs/frozen/16384x16-n24.json \
  "$source_dir/longx128-n64-s20261201.json" 28205 split fifo ABA 2.314:natural
bash "$dir/run_online.sh" cupti16 28215
bash "$dir/run_aggregate.sh" packed-high 28226
```

The physical runner prepares each prompt using the real FA3/Paged KV path and holds its first sample in the Native scheduler until the whole test batch can be released. Each recorded Decode step verifies the requested batch size and that no Prefill rows share the forward. It uses CUDA Graphs and synchronizes after each batch to read GPU event durations. This in-process control uses a synchronous scheduler. The open-loop tests use the original asynchronous serving path and actual NIXL imports.

The matching groups use observed Top-8 routes from a separate discovery run. The high and low partitions select the same source requests, equal B and identical context lengths, with each request counted once per policy and repeat. Predicted overlap uses held-out requests and no future routing at decision time. The explicitly labeled oracle can use future routing.

## Reduction and verification

```bash
result="$dir/results"
mkdir -p "$result"
"$py" -m "$pkg.reduce" --root "$raw" --out "$result/summary.json"
"$py" -m "$pkg.causal_replay" "$raw/routed-profiles/measure" "$result/causal_replay.json"
"$py" -m "$pkg.window_upper_bound" "$raw" "$result/summary.json" "$result/window_upper_bound.json"
"$py" -m "$pkg.operators" "$raw/operator-audit/measure" "$result/operators.json"
"$py" -m "$pkg.exact_state_audit" ../h200_moe_idle_runs/expert-ab-physical/measurements/captures \
  ../h200_moe_idle_runs/frozen "$result/exact_state_audit.json"
"$py" -m "$pkg.archive" "$raw" "$result/raw"
"$py" -m "$pkg.archive" "$raw" "$result/raw" --check
```

The archive index lists members, byte counts and SHA256 digests. When an archive exceeds the per-file threshold, its numerically ordered `.partNNN` files form the complete compressed stream when concatenated.

Render using Matplotlib 3.11.2. Use the repository's recorded verdict labels and the raw serving traces.

```bash
python -m "$pkg.render" --raw "$raw" --data "$result/summary.json" \
  --output "$result/figures" --predictions "$result/causal_replay.json" \
  --verdicts "$result/verdicts.json"
```

The clean online, physical match, CUPTI and routing-export runs use separate evidence labels. The request-free window bound holds each native handoff and first-token time fixed while removing some or all of the following decode service. The resulting window count is a counterfactual for the observed timeline.
