# Chunked prefill and speculative decoding

The study uses the frozen models, datasets, tokenizer contracts and lease setup from the [parent PD–SD study](../pd_sd_composability_discovery/README.md). Its starting revision is `f8c174bdfc639cb97557fbfba002e61164667e6f`. The working results directory defaults to `../h200_chunked_sd_runs`. All commands below run from the repository root.

## Runner and records

```bash
study=poc_flashvep/chunked_prefill_sd_coexecution
bash "$study/campaign.sh" pilot
bash "$study/confirm.sh" physical-smoke
bash "$study/confirm.sh" reference
bash "$study/confirm.sh" matched
bash "$study/confirm.sh" trace
bash "$study/confirm.sh" physical
bash "$study/confirm.sh" controls
bash "$study/confirm.sh" ladder
bash "$study/confirm.sh" latest-smoke
bash "$study/extension.sh" "$(date -d '+6 hours' +%s)"
PDSD_WALL_SECONDS=225 bash "$study/confirm.sh" transfer-screen
PDSD_WALL_SECONDS=225 bash "$study/confirm.sh" scale-phase-long
```

`campaign.sh run` also accepts an experiment ID, model family, topology, generation method, target row budget, explicit physical GPU group and the same serving CLI as the parent. Recorded host and GPU receipts use physical UUIDs. Completed and failed epochs retain their IDs and output. A recovered attempt uses a fresh ID. The lease validates approved burners and restores them when each run exits. Run one lease at a time.

`confirm.sh physical` exercises the native V1 target and replays real captured proposals on native causal slots. The full-block DFlash proposer stays unchanged. Sub-block rows in the physical matrix replay prefixes of those proposals to measure target verification. The physical target-only results include sampling and are accompanied by draft and stall observations from the online runs.

`latest.sh` runs an isolated release v0.34.0 Model Runner V2 control. Put its environment root in `runtime-candidates/vllm034/path.txt` under the raw output directory. The install record pins the public wheel, Torch and CUDA dependencies. The V2 arm sets `--max-num-scheduled-tokens` explicitly to preserve the target cap while allocating draft slots. SGLang uses the versioned alternate environment from the parent and runs its own within-runtime comparisons.

The packed V2 PD connector requires NIXL 1.5 or newer. The study used the public CUDA 13 wheels `nixl==1.5.2` and `nixl-cu13==1.5.2` in a PD-only import overlay. Its installation and import receipts live beside the V2 lock. The runner reads the overlay path from `runtime-candidates/vllm034/nixl152-overlay.txt`.

## Data and aggregations

For `confirm.sh natural`, link the four `*-natural-*.json` parent traces into the output `workloads/` folder and link the parent dataset folder at `datasets/`. Recreate the ShareGPT trace from the existing public session selection with `freeze_sharegpt.py` and its `--selected`, `--pages`, `--model` and `--out` arguments.

Create the exact output-only ablations and persistence traces with `freeze_controls.py --frozen ../h200_resource_pd_runs/frozen --out ../h200_chunked_sd_runs/workloads`. The persistence epochs record independent restarts and both use the same four repetitions of 128 frozen prompt identities with APC disabled. The logits probe replays an identical teacher-forced prefix at the first observed divergent token and forces only the query geometry for diagnosis.

```bash
module=poc_flashvep.chunked_prefill_sd_coexecution
raw=../h200_chunked_sd_runs
output=poc_flashvep/chunked_prefill_sd_coexecution/results
longbench=../h200_eada_runs/longbench
../mllm_epd_runtime_env/bin/python -m poc_flashvep.pd_sd_composability_discovery.quality \
  --root "$raw" --model ../h200_resource_pd_runs/models/qwen3-8b \
  --source "$longbench/qwen_128.json" --metrics "$longbench/scorer/official/metrics.py" \
  --metrics-deps "$longbench/scorer/deps" --out "$raw/task-quality.json"
python -m "$module.analyze" --root "$raw" --out "$output/summary.json"
python -m "$module.figures" --summary "$output/summary.json" --out "$output/figures" \
  --quality "$raw/task-quality.json" --decisions "$output/decisions.json"
python -m "$module.archive" --root "$raw" --out "$output"
```

The raw manifest identifies per-file hashes and checked compressed volumes. Each online cohort includes all offered request receipts, resolved layout, metric deltas and launch commands. V1 DFlash corrects its reservation before launch. The clean runs preserve observed SSE delivery gaps. Observer runs separate host monotonic timestamps from asynchronous CUDA event durations and keep bracketed overhead controls.

See the [experiment spec](../reports/chunked_prefill_sd_poc_spec.md), [prior work](../reports/chunked_prefill_sd_prior_work.md), and [study summary](../reports/chunked_prefill_sd_final_summary.md).
