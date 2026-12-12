# Phase VII: SD-aware deployment selection

This package implements a static deployment choice for Native Agg and P/DV.
It uses the Phase VI serving paths. It does not modify the installed vLLM.
It does not resume TTS-PDV.

See [EVALUATION.md](EVALUATION.md) for the measurement contract.
The commands use separate paths for inputs, history, and held-out outcomes.
Each run uses a fresh output path.

## Reproduce the sequence

1. Build grouped input banks with `history_builder`. Supply the earlier
   prompt banks and serving roots. The command reads prior input metadata.
   It does not read performance labels.
2. Add the pinned long-context source with `long_qa`. Freeze the serving
   contracts with `test_contracts` and `test_specs.json`.
3. Use the approved GPU reservation harness to run calibration and
   same-TP Target AR controls. Read their full-token receipts with
   `correctness`. Generate the candidate registry.
4. Extract history with `history_dataset`. Fit M0, M1, and M2 with
   `deployment_optimizer`. Supply qualified physical and KV receipts.
   Save `selection_lock.json` before the first held-out start.
5. Reserve the physical GPU set for one registered case. Use
   `deployment_launcher` with the lock digest to start each arm. The same
   executable runs the selected configuration and the remaining candidates.
6. After serving, use `evaluation` and `offline_oracle` to score the
   measured deployments. Run `track_a_summary` and `plotting` for figures.
7. Use `inventory` to record raw-file checksums, including the sealed lock
   and deployment receipts. Use `release` for the compact Git artifacts.

The raw archive retains exact commands and source digests. The report
links to the compact release. Do not copy the raw Engine credentials,
prompt tokens, or output tokens into Git.

## Example CPU commands

```sh
python -B -m poc_flashvep.sd_pdv_phase7.history_dataset \
  --archive /path/to/earlier/raw --raw /path/to/phase7/raw \
  --split /path/to/split_manifest.json --out /path/to/new/history

python -B -m poc_flashvep.sd_pdv_phase7.deployment_optimizer \
  --history /path/to/new/history --physical /path/to/physical_profiles.json \
  --kv /path/to/paired_comparisons.json --registry /path/to/candidates.json \
  --test /path/to/test_manifest.json --out /path/to/new/lock

python -B -m poc_flashvep.sd_pdv_phase7.evaluation \
  --raw /path/to/phase7/raw --lock /path/to/new/lock/selection_lock.json \
  --out /path/to/new/evaluation --sensitivity
```

The GPU launcher checks the sealed input hash, GPU list, and repeat index.
The evaluator checks actual prompt order and recorded scheduled arrival times.
The allocator does not read held-out output lengths or acceptance counters.

The Phase VII archive is `/home/esjung/external/sd-pdv-phase7-20261212`.
The release includes the registered plans, execution receipts, and a
checksum index. Use those receipts for the exact GPU commands. Set a new
deadline and use a new reservation and output path for a new campaign.

To re-account the qualified 1K/1,024 independent start without using GPUs:

```sh
phase7_raw=/home/esjung/external/sd-pdv-phase7-20261212
phase7_run="$phase7_raw/runs/a_dflash_i1k_o1024_repeat_unmarked"
phase7_review=$(mktemp -d)
python -B -m poc_flashvep.sd_pdv_phase7.communication_accounting \
  --matching position \
  --local "$phase7_run/pd" \
  --remote "$phase7_run/pv_shared_ref" \
  --out "$phase7_review/physical.json"
```

To regenerate the figures without reading token payloads, run this command
from the worktree after checking out the release:

```sh
phase7_release=poc_flashvep/sd_pdv_phase7/artifacts
phase7_figures=$(mktemp -d)
python -B -m poc_flashvep.sd_pdv_phase7.plotting \
  --track-a "$phase7_release/track_a_summary.json" \
  --evaluation "$phase7_release/evaluation.json" \
  --lock "$phase7_release/selection_lock.json" \
  --validation "$phase7_release/validation.json" \
  --physical "$phase7_release/physical_training_anchors.json" \
  --sensitivity "$phase7_release/slo_sensitivity.csv" \
  --out "$phase7_figures"
```

If a lease ends between layouts, keep the old receipt. Start a new output
directory with `--continue-from OLD.deployment.json` under the same lock.
The launcher validates the old receipts and runs only missing layouts.
It preserves a valid layout even when it misses its SLO.

## Prior work

- [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)
  jointly chooses Prefill/Decode resources and parallelism for serving SLOs.
  Aggregate capacity is an important control, not a weak baseline.
- [TaiChi](https://arxiv.org/abs/2508.01989) combines aggregation and
  disaggregation with adjustable instance capabilities and request scheduling.
  This experiment tests a static native choice. It does not reproduce TaiChi.
- [TriInfer](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf)
  uses E/P/D throughput estimates and replays historical requests.
  Its evaluation keeps one tenth for history and the rest for evaluation.
  Phase VII's 90:10 document split puts 90% into history. It is not
  TriInfer's training split or an implementation of its profiler.
- [MineDraft](https://proceedings.mlr.press/v306/tang26w.html),
  [StarSD](https://arxiv.org/abs/2601.21622), and
  [SwiftSpec](https://arxiv.org/abs/2506.11309) motivate separate or overlapping
  drafting. The Graph PV/D control uses the earlier mechanism ports.
  It is not a full reproduction of those systems.
- [SPECTRE](https://arxiv.org/abs/2605.08151) lets a small model accept its
  own requests as well as assist a target. Its worker use is not the same
  as a dedicated Draft GPU.
