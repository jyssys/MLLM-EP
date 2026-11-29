# Reproduction

Run from an isolated checkout at the requested branch. The experiment uses the pinned BF16 checkpoints and the vLLM/NIXL and Huginn environments that were validated on the H200 server. The hardware lease wraps only explicitly selected GPUs and restores each verified burner as soon as its epoch closes. The scripts accept server, runtime, run, and checkpoint paths through the `HYBRID_*` environment variables in [run.sh](run.sh). On another system, use the original launch arguments from the receipts with that system's existing resource manager.

## Execution

```bash
study=poc_flashvep/disaggregated_hybrid_inference_discovery
bash "$study/run.sh" p-capacity p-capacity-repeat
bash "$study/run.sh" native native-repeat
VLLM_USE_V2_MODEL_RUNNER=0 bash "$study/run.sh" native native-packed-repeat
bash "$study/run.sh" native-spec native-spec-repeat
bash "$study/run.sh" native-eagle native-eagle-repeat
VLLM_USE_V2_MODEL_RUNNER=0 bash "$study/run.sh" native-ngram native-ngram-packed-repeat
VLLM_USE_V2_MODEL_RUNNER=0 bash "$study/run.sh" native-eagle native-eagle-v1-repeat
bash "$study/run.sh" aggregate aggregate-repeat
bash "$study/run.sh" profile profile-repeat
bash "$study/run.sh" physical physical-repeat
bash "$study/run.sh" physical-oneshot physical-oneshot-repeat
bash "$study/run.sh" physical-natural physical-natural-repeat
bash "$study/run.sh" physical-moe physical-moe-repeat
bash "$study/run.sh" loop loop-repeat
bash "$study/run.sh" visual visual-repeat
bash "$study/run.sh" visual-natural visual-natural-repeat
bash "$study/run.sh" visual-ablation visual-ablation-repeat
bash "$study/run_early.sh" smoke early-smoke-repeat
bash "$study/run_early.sh" confirm early-confirm-repeat
bash "$study/run_early.sh" quality early-quality-repeat
bash "$study/run_early.sh" apc-fifo early-apc-fifo-repeat
bash "$study/run_early.sh" apc-adaptive early-apc-adaptive-repeat
```

The GPU epochs are sequential for the final comparison. The independent target, draft, and upper-bound contracts appear in the [specification](../reports/disaggregated_hybrid_inference_poc_spec.md). For older successful control runs, the [prior-work audit](../reports/disaggregated_hybrid_prior_work.md) points to pinned Git objects.

Use `assets.py` to fetch the four pinned draft checkpoints into the run directory's `model-assets` folder. For the quality arm, `natural.py freeze` renders verbatim LongBench requests with the pinned non-thinking Target tokenizer into `verbatim-n64.json`. The exact recorded trace is also in the archive. The shared LongBench scorer verifies the publisher's scoring-module and dependency hashes. The visual ablation uses `visual_spec --once-repeats 3` with its full launch command in the epoch's state receipt. The worker layout receipt establishes whether the requested packed layout was allocated.

## Evidence and reduction

- `results/summary.json` is the reduced evidence for physical and online arms. `results/matched_opportunity.json` holds equality tables and the explicitly future-aware calendar.
- `results/raw.tar.gz` holds stdout, failure records, original timestamps, launch commands, model revisions, workload hashes, topology, and GPU lifecycle receipts. The adjacent manifest records SHA-256 for each member. Input assets and weights retain their original paths and revisions. The raw archive intentionally excludes model binaries and image payloads.
- `analyze.py` and `opportunity.py` reduce the extraction. `figures.py` uses Matplotlib, and `archive.py` reconstructs the raw archive after the last GPU epoch. The shared `analysis_native.py` evaluates the CUPTI online guard and aligns its recorded clocks.

The following reproduces the reductions and figures without a GPU. The raw directory may point to the original run root or an extracted archive.

```bash
study=poc_flashvep/disaggregated_hybrid_inference_discovery
module=poc_flashvep.disaggregated_hybrid_inference_discovery
raw=$(mktemp -d)
tar -xzf "$study/results/raw.tar.gz" -C "$raw"
python -m "$module.analyze" --online "$raw" --out "$raw/summary.json" \
  --study "$raw/physical-v2/results.jsonl" --study "$raw/physical-fa3/results.jsonl" \
  --study "$raw/campaign-physical-oneshot/results.jsonl" --study "$raw/campaign-physical-natural/results.jsonl" \
  --study "$raw/campaign-physical-moe/results.jsonl" --loop "$raw/campaign-loop/results.jsonl" \
  --visual "$raw/campaign-visual/results.jsonl" --visual "$raw/campaign-visual-natural/results.jsonl" \
  --visual "$raw/campaign-visual-ablation/results.jsonl"
python -m "$module.opportunity" --online "$raw" --physical "$raw/physical-fa3/results.jsonl" \
  --out "$raw/matched_opportunity.json"
python -m "$module.figures" --summary "$raw/summary.json" --dense-raw "$raw/physical-fa3/results.jsonl" \
  --visual-raw "$raw/campaign-visual/results.jsonl" --verdict "$study/results/verdict.json" --out "$raw/figures"
```

The reports index actual arms, classify failed attempts, and mark unexecuted comparisons. N denotes submitted requests in open-loop trials, never a batch size.
