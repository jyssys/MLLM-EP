# Speculation-aware Agg and PD controls

Run from the repository root on the H200 host. The parent experiment supplies the pinned models, tokenized prompts, packed HND NIXL runtime, and lease code. The default raw run directory is `../h200_spec_elastic_runs`. The lease checks the identity of the approved `train_lm.py` workers, releases the selected devices for each epoch, and restores those workers on close.

```bash
study=poc_flashvep/speculation_aware_elastic_serving
bash "$study/campaign.sh" primary
bash "$study/confirm.sh" geometry
bash "$study/campaign.sh" calibration
bash "$study/campaign.sh" secondary
bash "$study/confirm.sh" tuned-pd
```

The tuned-PD script also repeats the ambiguous 8K/128 cell with two independent restarts and a separately served set of 64 prompts. `geometry` records retired scheduler rows and actual verified output with a clean/instrumented/clean bracket.

To construct the balanced D calibration groups, use the recorded `long-observer.json` files from PD EAGLE3 width 3 and DFlash width 15.

```bash
module=poc_flashvep.speculation_aware_elastic_serving
raw=../h200_spec_elastic_runs
source=../h200_resource_pd_runs/frozen/16384x128-n128.json
python -m "$module.freeze_domains" --source "$source" --method eagle3 --out "$raw/workloads" \
  --receipt "$raw/geometry-dense-pd-eagle3-k3/result/long-observer.json"
python -m "$module.freeze_domains" --source "$source" --method dflash --out "$raw/workloads" \
  --receipt "$raw/geometry-dense-pd-dflash-k15/result/long-observer.json"
```

The selection receipts hash the calibration, original prompts, and generated traces. Faster and slower cohorts have the same source-domain balance, requested lengths and scheduled arrival offsets. The selected prompts are replayed with APC disabled. The experiment uses the new runs' measured acceptance and outputs for all conclusions.

```bash
bash "$study/confirm.sh" domains
bash "$study/confirm.sh" scale
bash "$study/confirm.sh" hybrid
bash "$study/confirm.sh" restart-probe
bash "$study/confirm.sh" scopes
bash "$study/confirm.sh" heldout
bash "$study/confirm.sh" moe
bash "$study/confirm.sh" n512 1 1
bash "$study/confirm.sh" n512 3 1
bash "$study/confirm.sh" repeat 2
bash "$study/confirm.sh" repeat 3
bash "$study/confirm.sh" logits
bash "$study/quality.sh"
```

`scopes` now runs the fixed-K corpus and continuous serving tests before the context-only producer calibration. Its CUDA event sampling rate is one out of 32 native iterations. `restart-probe` uses the same two physical devices in both directions. Its resident control keeps packed NIXL endpoints live and waits for existing requests to finish before changing the route. The process-restart control includes graph and engine initialization and the first waiting request. Both finish all submitted requests in their original placement. `hybrid` compares three static routing shares on one PD pair and two aggregate replicas.

The fixed-width tests are also available separately after the prompt-group calibrations in `domains` and `hybrid`. DFlash's natural PD clean replay supplies a second observer control under the same trace and layout. The 4-GPU series matches each placement on the same arrival trace and device set.

```bash
bash "$study/fixed_k.sh" datasets
bash "$study/fixed_k.sh" long
bash "$study/fixed_k.sh" scale eagle3
bash "$study/fixed_k.sh" scale dflash
bash "$study/fixed_k.sh" scale-c256
bash "$study/fixed_k.sh" reverse-dflash
```

```bash
results="$study/results"
mkdir -p "$results"
python -m "$module.analyze" --root "$raw" --out "$results/summary.json"
python -m "$module.predict" --root "$raw" --summary "$results/summary.json" --out "$results/prediction.json"
python -m "$module.temporal" --root "$raw" --summary "$results/summary.json" --out "$results/temporal.json"
python -m "$module.figures" --summary "$results/summary.json" --prediction "$results/prediction.json" \
  --decisions "$results/decisions.json" --temporal "$results/temporal.json" --out "$results/figures"
python -m "$module.archive" --root "$raw" --out "$results/raw"
```

The analysis command preserves all offered requests for SLO counting, aligns every architecture pair by prompt identity and scheduled offsets, and separates clean online observations from instrumented probes. Prediction uses NumPy and estimates held-out static continuation cost. See the [preregistered experiment contract](../reports/speculation_aware_elastic_poc_spec.md) and [source and cost-model audit](../reports/sd_calibrated_dynamic_baseline.md).

The archive manifest includes per-file hashes, server launch commands, model and layout receipts, and the borrowed workload files under `inputs/`. The source workload path relative to the H200 host repository is kept within `inputs/` for reconstruction on a different workspace.
