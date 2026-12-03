# PD + TTS / D-assisted speculative prefill — reproduction

The experiment uses public prompts, original BF16 checkpoints and a native vLLM HTTP/NIXL runtime. The result reports are in [reports](../reports/). Read the [frozen gates](../reports/pd_tts_salience_workload_reduction_poc_spec.md) before running a candidate.

## Runtime and artifacts

- Measured host: eight H100 SXM GPUs, 81,559 MiB per device, all-pair NV18, NVIDIA driver 570.211.01. See `evidence/environment.json` for the physical map and versions.
- Python environment: vLLM 0.32.0, PyTorch 2.13.0+cu129, NIXL 1.4.1 and Transformers 5.19.0. Diagnostic replay uses Nsight Systems 2024.6.2.225. CPU plotting uses Matplotlib 3.11.0; symbolic grading uses math-verify 0.9.0.
- `evidence/configs/` records frozen native serving commands and controls. The absolute paths and GPU indices are for the measured H100 server. Adapt paths, free GPU assignments and ports on another host.
- `evidence/workloads/` contains manifest receipts and hashes, not model or dataset copies. Compressed HTTP traces include the responses, observed token IDs, timestamps, connector counters and launch hashes. Original salience arrays, source datasets and Nsight binaries are external. The artifacts receipt gives their sizes and hashes.
- Numeric evidence categories do not imply equivalence. Fixed-output and natural EOS cohorts stay separate. Prepared-prompt rows exclude draft execution. Static proxy placement is not native direct PD parallel sampling.

## Build public manifests

Run commands from the repository root. Use the same model revision for model weights and tokenizer. Download the pinned public sources with `huggingface-cli download` or `hf download` in the installed version. The commands below require a Python interpreter that can read the AIME Parquet file through PyArrow.

| HF repository | Revision | Input |
|---|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | Model and tokenizer |
| Qwen/Qwen3-30B-A3B | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | Model and tokenizer |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | Main drafter |
| Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Calibration control |
| HuggingFaceH4/MATH-500 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test.jsonl` |
| HuggingFaceH4/aime_2024 | `2fe88a2f1091d5048c0f36abc874fb997b3dd99a` | `data/train-00000-of-00001.parquet` |
| THUDM/LongBench | `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` | `data.zip` |

```bash
module=poc_flashvep.pd_tts_salience_workload_reduction
experiment=poc_flashvep/pd_tts_salience_workload_reduction

# POINT THESE to the local snapshots and data files. Use a fresh run directory.
runtime=/path/to/vllm-venv/bin/python
math_py=/path/to/python-with-pyarrow
target=/path/to/Qwen3-8B/snapshot
draft=/path/to/Qwen3-0.6B/snapshot
math=/path/to/MATH-500/test.jsonl
aime=/path/to/aime_2024/data/train-00000-of-00001.parquet
archive=/path/to/LongBench/data.zip
research_run=$(mktemp -d /tmp/tts-salience.XXXXXXXX)

"$runtime" -B -m "$module.workloads" reason --model "$target" --math "$math" --aime "$aime" \
  --parquet-python "$math_py" --count 32 --cap 8192 --qps .35 \
  --heldout --arrival-seed 620104 --output "$research_run/a8_heldout.json"
"$runtime" -B -m "$module.workloads" qa --model "$target" --archive "$archive" \
  --per-task 12 --cap 96 --qps 4 --output "$research_run/b_cal.json"

"$runtime" -B -m "$module.salience" score --gpu 6 --draft "$draft" --target "$target" \
  --manifest "$research_run/b_cal.json" --out "$research_run/b_cal_scores.json.gz"
"$runtime" -B -m "$module.salience" compress --manifest "$research_run/b_cal.json" \
  --scores "$research_run/b_cal_scores.json.gz" --policies draft span random headtail query \
  --out "$research_run/selected"
```

Use the source pins, seeds and selection arguments in the compact receipts for other cohorts. For `b_adaptive128`, exclude the calibration, first held-out and validation manifests with three `--exclude` options. The rule in `evidence/b/adaptive_mass_frozen.json` is frozen. Do not use held-out labels to choose its threshold.

## Run and check

Copy a serving plan and adjust its runtime, model, manifest and ports. The launcher checks GPU and port availability. It neither stops burners nor takes over other processes. Leave the GPU group available before starting. Use an unused subdirectory under the experiment's `evidence/`; the stop command checks that exact location.

```bash
"$runtime" -B -m "$module.series" --plan /path/to/adjusted_plan.json \
  --out "$experiment/evidence/repro"
"$runtime" -B -m "$module.analyze" --raw "$experiment"/evidence/a/main_n8/*.json.gz \
  "$experiment"/evidence/b/native_pd_fixed*.json.gz --out "$research_run/recalculated"
"$runtime" -B -m unittest -v "$module.test_contract"
python3 -B -m "$module.figures" --evidence "$experiment/evidence" --out "$research_run/figures"
```

For an isolated profiler control, use `run_role_capture` and the matched raw baseline. Keep the clean/profile/clean result even if it fails the observer gate. Do not use a captured quiet interval as a prediction of future Decode headroom.

For a native candidate comparison, keep the same independent Server Starts, offered arrivals, sample seeds, EOS contract and resource budget. Do not infer a scheduler speedup from the token-balance Oracle or from `pd_prepared*` / `agg_dp2_prepared*`.

The fixed-output confirmation has three fresh starts. It uses the same 12 held requests and arrival seed 83491 across all starts. Generate both context manifests with `workloads reason-control --skip 16 --count 12 --cap 128 --qps 1.6 --exact-length ...`. Use separate API and side-channel port ranges. Reverse case order only in the second start as recorded in its receipt. Recompute paired log-ratio CIs with `confirm`. These controls do not reuse natural quality results as fixed-output results.
