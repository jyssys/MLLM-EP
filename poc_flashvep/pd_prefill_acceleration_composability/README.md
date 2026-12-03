# PD + Prefill Acceleration Composability — H100 PoC

This campaign keeps the [English specification](../reports/pd_prefill_acceleration_composability_poc_spec.md) unchanged. Start with the [final summary](../reports/pd_prefill_acceleration_composability_final_summary.md). See [environment.md](environment.md) for GPU and runtime provenance. See the [support and prior-art audit](../reports/pd_prefill_acceleration_support_prior_art_audit.md) for configurations that could not run faithfully.

## Evidence layout

| Path | Content |
|---|---|
| `workloads/` | Deterministic source IDs, actual lengths, scheduled offsets, seeds, prompt hashes and full-manifest hashes. The receipts omit source token IDs. |
| `dense_results/` | Original per-request streams, metrics snapshots, launch commands, GPU ownership receipts, and failures. Each subfolder is a screening series. Each arm starts independent server processes. |
| `hybrid/` | Same-checkpoint Qwen3.5-9B experiments, output parity checks, and connector evidence. See its [README](hybrid/README.md). |
| `pcp/` | DeepSeek-V2-Lite-Chat native PCP experiments and startup/correctness gates. See its [README](pcp/README.md). |
| `analysis/` | Recomputed metrics and figure source data. See `analyze_dense.py` and `plot_dense.py`. |

## Reproduce the Dense factorial

Use the [0.26.0 CUDA 12.9 release](https://github.com/vllm-project/vllm/releases/tag/v0.26.0) and the package versions in [environment.md](environment.md). The model and dataset can be downloaded on the target server. The pinned Dataset is `THUDM/LongBench` at `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`, file `data.zip`. The pinned model is `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`. Keep the model in its original BF16 format.

Run from the repository root. Set `poc_python`, `poc_model`, `poc_longbench_zip` and `poc_data` to verified paths. Select two locally approved, released GPUs and unused loopback ports. This launcher refuses to share either GPU with another GPU process. It does not stop burners itself.

```bash
mod=poc_flashvep.pd_prefill_acceleration_composability
while read -r name input output n rate share seed; do
    "$poc_python" -B -m "$mod.freeze_workload" \
      --model-path "$poc_model" --archive "$poc_longbench_zip" \
      --output "$poc_data/manifests/$name.json" --input "$input" --output-tokens "$output" \
      --count "$n" --rate "$rate" --shared-fraction "$share" --seed "$seed" \
      --arrival-seed 18002 --replicas 2 --receipt "$poc_data/workloads/$name.json"
done <<'RECIPES'
smoke_4k16 4096 16 8 1.5 .75 22026
warm_16k16_q3 16384 16 32 3 .75 22027
cold_16k16_q3 16384 16 32 3 0 22027
balanced_4k128_q3 4096 128 32 3 0 22028
warm_16k16_burst 16384 16 32 0 .75 22030
warm_16k16_q1 16384 16 32 1 .75 22027
warm_16k16_q6 16384 16 32 6 .75 22027
warm_16k16_q12 16384 16 32 12 .75 22027
long_32k32_q1p5 32768 32 32 1.5 0 22039
decode_2k512_q1p5 2048 512 32 1.5 0 22040
balanced_16k128_q2 16384 128 32 2 0 22033
RECIPES

"$poc_python" -B -m "$mod.dense" \
  --python "$poc_python" --model "$poc_model" --gpus 2 3 --port 29720 \
  --start-timeout 480 --output-dir "$poc_data/dense_results/screen3" \
  --manifest "$poc_data/manifests/smoke_4k16.json" \
  --manifest "$poc_data/manifests/warm_16k16_q3.json" \
  --manifest "$poc_data/manifests/cold_16k16_q3.json" \
  --manifest "$poc_data/manifests/balanced_4k128_q3.json" \
  --manifest "$poc_data/manifests/warm_16k16_q6.json" \
  --manifest "$poc_data/manifests/long_32k32_q1p5.json" \
  --manifest "$poc_data/manifests/decode_2k512_q1p5.json" --arms A0 A1 P1 P0

"$poc_python" -B -m "$mod.analyze_dense" --input "$poc_data/dense_results" --output "$poc_data/analysis"
"$poc_python" -B -m "$mod.plot_dense" --start screen3 \
  --analysis "$poc_data/analysis/dense_attribution.json" --output "$poc_data/analysis/figures"
"$poc_python" -B -m "$mod.verify_evidence" "$poc_data" --full-dense-manifests "$poc_data/manifests"
"$poc_python" -B -m unittest "$mod.test_benchmark" "$mod.test_dense" -v
```

Verify reconstructed manifest SHA-256 values against `workloads/`. The fixed-work traces use exact-length excerpts of real documents. They are not unmodified LongBench accuracy evaluations. The repeated-prefix trace shares 75% of the prompt by construction. It is a cache control, not a claim about the population frequency of prefix reuse. Do not pool it with the distinct-prompt condition.

`A0/A1` run two full-model replicas with APC off/on. `P0/P1` run one physical P device and one physical D device with APC off/on. `EA0/EA1` set FlashAttention 2/3 on Agg; `EP0/EP1` set FlashAttention 2/3 on P with D fixed at FlashAttention 3. In that comparison, Agg changes the backend for both phases. Confirm actual dispatch in the server logs. The attempt status and output parity matter more than the requested flags.

The primary Dense lanes use 24 GiB KV per GPU, block size 16, token budget 8,192, sequence cap 64, and HND. The v0.32 server reports HND as `LBHNC`. In `native032_layout`, arms `PB0/PB1` request native `BLHNC` with APC off/on. In `native032_block128`, the separate control uses `--block-size 128` with the same byte budget. The launcher records full arguments and physical GPU UUIDs. It prefixes the requested Python environment's `bin` directory for FlashInfer JIT. Each arm uses fresh HTTP and NIXL side-channel ports.

The first Dense series failed to launch at the Ninja lookup. The second series completed P0 and retained the other arms' address-reuse failures. The corrected launcher keeps each arm's ports distinct. Earlier raw launch receipts contain the full command. The later receipts also contain source-file SHA-256 values. If an older series was in flight during a launcher-only edit, use its recorded launch parameters as the run contract; its source hash can refer to the saved launcher on disk.

To repeat the newer runtime dry run, set `poc_python` to the separate v0.32 CUDA 12.9 environment. Use the same model, context and GPU budgets. Request these two manifests: `smoke_4k16.json` and `warm_16k16_q3.json`. Use `--arms P0 PB0 P1 PB1 A0 A1` for `native032_layout`. Use `--arms P0 P1 --block-size 128` for `native032_block128`. Do not set a different host driver or permissions to reproduce the measurement.

Track E's `flash_backend_screen` requests `cold_16k16_q3.json` and `long_32k32_q1p5.json` with `--arms EA0 EA1 EP0 EP1` in v0.26. The alternate `flashinfer032` screen uses `cold_16k16_q3.json` and `--arms EA1 EFA EP1 EFP` in v0.32. The FlashInfer control applies the backend to both P and D; it is not a P-only kernel contrast.

## Metrics

The client follows the frozen open-loop schedule. It sends the full prompt to P in PD, uses the returned native KV descriptor, and discards P's sample. The first streamed D token determines TTFT. The Agg stream uses its own first token. None of the clients pace generated tokens.

TTFT is scheduled arrival to first streamed token. TPOT uses the first-to-last token span divided by output length minus one. TBT uses positive client delivery gaps. Zero gaps from multiple tokens in one delivery are counted separately. Failed or ineligible requests do not pass Decode SLO. The Decode SLO is request TPOT ≤33 ms and every observed positive gap ≤34 ms. Joint SLO also requires TTFT ≤5,000 ms. Goodput is joint-success requests per second from the first scheduled arrival through the last completion or failure. The output-token goodput is also recorded. Finite-cohort throughput is not sustainable capacity.

The server aggregate histograms and client request boundaries are separate from NIXL transfer telemetry. Neither provides GPU-exclusive operator time or proof of a Decode-safe execution window.
