# Reproduce PD–SD composability on the H200 server

The experiment uses the existing pinned BF16 Targets and native vLLM/H200 runtime. The approved GPU lease releases only the requested burner devices and restores them after each epoch. Original worktrees and training scripts are preserved. Run duplicate experiments under a fresh output root.

Set `PDSD_SERVER_ROOT`, `PDSD_INPUT_ROOT`, `PDSD_RUNTIME` and `PDSD_RUN_ROOT` if your model, runtime or output paths differ from the recorded server. Each raw epoch supplies the actual child argv, assigned UUIDs and GPU state. The baseline launch uses supported native serving controls.

## Models and workload inputs

```bash
study=poc_flashvep/pd_sd_composability_discovery
mod=poc_flashvep.pd_sd_composability_discovery
runtime=$(realpath ../mllm_epd_runtime_env)
raw=$(realpath -m ../h200_composability_runs)
prior=$(realpath ../h200_resource_pd_runs)
longbench=$(realpath ../h200_eada_runs/longbench)
mkdir -p "$raw/datasets" "$raw/model-assets"
"$runtime/bin/python" -m "$mod.assets" --out "$raw/model-assets" dense-dflash moe-eagle3 moe-dflash dense-sglang-eagle3
curl -fsSL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o "$raw/datasets/gsm8k-test.jsonl"
curl -fsSL https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz -o "$raw/datasets/humaneval.jsonl.gz"
"$runtime/bin/python" -m "$mod.workloads" --model "$prior/models/qwen3-8b" --longbench "$longbench/qwen_128.json" --frozen "$prior/frozen" --datasets "$raw/datasets" --out "$raw/workloads" --longbench-archive "$longbench/data.zip" --longbench-templates "$longbench/dataset2prompt.json"
```

The earlier study documents how to regenerate `frozen/` and the original LongBench cohort from the pinned dataset revision. Verify regenerated input files against `frozen_input_receipt.json`, `workloads/manifest.json` and the SHA-256 in each executed run. [Frozen inputs and model preparation](../pd_resource_complementary_parallelism/README.md#workload)

The inherited Dense EAGLE3 model is RedHatAI/Qwen3-8B-speculator.eagle3 at revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`. The pinned Target revisions and manifest hashes are recorded in the [runtime audit](../reports/pd_sd_runtime_support_audit.md).

## Native experiments

```bash
frozen=$(realpath ../h200_resource_pd_runs/frozen)
bash "$study/run.sh" dense-pd-dflash-smoke-v2 5,6 dense pd dflash --limit 8 --case "smoke:$frozen/4096x128-n64.json:3.0"
for method in dflash eagle3; do
    bash "$study/run.sh" "dense-dp-$method-smoke-v2" 5,6 dense dp "$method" --limit 8 --case "smoke:$frozen/4096x128-n64.json:3.0"
done
bash "$study/run.sh" dense-pd-eagle3-smoke-v2 5,6 dense pd eagle3 --limit 8 --case "smoke:$frozen/4096x128-n64.json:3.0"
for phase in calibration primary attribution confirmation intervention generality moe grid apc practical relative long-confirm backend decode-resident standalone-profile capacity-intervention; do
    bash "$study/campaign.sh" "$phase"
done
```

Calibration freezes the same eligible Target page count in the six Dense arms and chooses a common EAGLE3 budget on separate GSM8K prompts. The practical arms tune the batch-token budget and allow memory sizing. The `--omit-p-dflash-query` intervention replaces the producer's proposal call in-process and keeps the stock context KV write. Observer qualification uses a clean, instrumented and clean sequence, a 5% latency guard, and equal completed output lengths. The correctness reduction records exact token equality separately.

Each independent run has `state/environment.json` and a completion or failure receipt. Execute the Teacher-forced or official scoring commands from the detailed source files using the archived paths. HumanEval evaluates with official tests after a declared chat-to-completion transformation in a disposable environment with no network or host-file access.

The SGLang arms use release 0.5.23, SMG 1.15.0, NIXL 1.4.1 and the official CUDA 13.0.3 toolkit in separate environments. The archived wheel lock and install receipts supply exact package digests. Set `runtime-candidates/sglang/path.txt` in the raw root to the absolute path of the Python environment and `toolkit-path.txt` to the CUDA 13.0 root with `bin/nvcc`. Save the launch help as `server-help.txt` beside them. Run `sglang_campaign.sh smoke` followed by `sglang_campaign.sh online`. The native gate checks actual Target token capacity and verifies that SD ran on the streamed outputs.

The long-cohort native DFlash budget confirmation runs with `bash "$study/campaign.sh" dflash-budget-long`. It uses the same N512 input and single modified P budget as the N128 cause test, and leaves the D and cache configuration fixed.

## Generation replay and scoring

```bash
prior=$(realpath ../h200_resource_pd_runs)
export PATH="$runtime/bin:$PATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_KV_CACHE_LAYOUT=HND VLLM_USE_FLASHINFER_SAMPLER=0
read -r _ _ k < "$raw/factorial_contract.txt"
for method in ar eagle3 dflash; do
    args=()
    if [[ $method == eagle3 ]]; then
        args=(--draft "$(realpath ../h200_hybrid_runs/model-assets/qwen3-8b-eagle3)" --proposal-count "$k")
    elif [[ $method == dflash ]]; then
        args=(--draft "$raw/model-assets/dense-dflash")
    fi
    epoch="$raw/dense-$method-witness"
    "$runtime/bin/python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
        --run-dir "$epoch" --devices 6 --wall-seconds 1600 -- \
        taskset --cpu-list 1,3,5,7,9,11,13,15 "$runtime/bin/python" -m "$mod.witness" \
        --root "$raw" --source "$prior/frozen/16384x128-n128.json" --model "$prior/models/qwen3-8b" \
        --out "$epoch/logit-witness.json" --method "$method" "${args[@]}"
done
"$runtime/bin/python" -m "$mod.quality" --root "$raw" --model "$prior/models/qwen3-8b" \
    --source ../h200_eada_runs/longbench/qwen_128.json \
    --metrics ../h200_eada_runs/longbench/scorer/official/metrics.py \
    --metrics-deps ../h200_eada_runs/longbench/scorer/deps --out "$raw/task-quality.json"
```

## Reductions

```bash
extract=$(mktemp -d)
tar -xzf "$study/results/raw.tar.gz" -C "$extract"
python -m "$mod.analyze" --root "$extract" --out "$extract/summary.json"
python -m "$mod.figures" --raw "$extract" --summary "$extract/summary.json" --out "$extract/figures"
```

The figures use Matplotlib 3.11.2. Create a new evidence archive with `python -m "$mod.archive" --root "$raw" --out "$study/results/raw.tar.gz"`. The archive includes event and Serving receipts and hashes. It references the frozen source corpora through the executed commands and the corpus manifest. The same reducer regenerates the numerical results from the archived requests and traces.
