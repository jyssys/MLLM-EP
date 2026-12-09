# SD-PDV Motivation Discovery

This PoC measures Qwen3-8B speculative decoding on H100. It compares native aggregation with native P/DV. It also checks whether a released parallel draft runtime can run on the same two-GPU budget.

Read the [research report](../reports/sd_pdv_motivation_discovery_summary.md) for the results and evidence limits. The frozen data tables, figures, and GPU reservation receipts are in [artifacts](artifacts/).

## Reproduce a serving arm

Run from this repository root. Use a new result root. Use the pinned vLLM environment and model snapshots in `config.py`. Confirm the physical GPU lease before starting any worker.

```bash
native=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python
run_root=/home/esjung/external/sd-pdv-discovery-reproduction
module=poc_flashvep.sd_pdv_motivation_discovery
"$native" -B -m "$module.prepare" --out "$run_root/manifests" --n 72
"$native" -B -m "$module.prepare" --out "$run_root/manifests" --split holdout --n 136 --exclude-screen
"$native" -B -m "$module.serve" --method eagle3 --producer-spec \
  --gpus 0,1 --port 30100 --out "$run_root/runs/eagle3_new_start" \
  --pools "$run_root/manifests" --workloads w1,w4 --split holdout --n 128 --seed 950001
```

The launcher refuses a GPU with an active process. The original runs used the repository GPU lease helper. Its receipt records the exact launch command and CPU affinity. Do not reuse an existing result directory.

The input matrix uses actual LongBench passages. The fixed-length tests crop content and suppress EOS to test a fixed work budget. W6 permits natural EOS. No test inserts padding or forces speculative rejection.

## Reservation and profiler receipts

The raw root retains engine logs, HTTP receipts, the complete event traces, and all input manifests. The Git archive carries hashes, derived measures, input fingerprints, and a short device timeline. The model weights, environment, and full GPU traces remain on the server.

- `serve.py` records native HTTP responses and engine counters. TTFT starts at the scheduled arrival. TPOT uses verified output IDs.
- `stages.py` labels the native calls for device attribution. `activity.cc` collects CUPTI activities. It does not change the native scheduler or the rejection sampler.
- `analyze.py` computes exclusive GPU activity from device events. It keeps overlaps, mixed batches, and unclassified activity separate.
- `interference.py` tests co-resident prefill and independent Draft with fixed work. It does not reproduce the full D→V→D pipeline.
- `legacy_minedraft.py` and `mine_offline.py` use the released MineDraft plugin in a separate vLLM 0.9.2 environment. The offline check cannot qualify an online placement.

Build the reduced capture helper with the CUDA 12.8 headers and the pinned runtime's CUPTI library. Use the library directory from the runtime, not the system default.

```bash
cuda_include=/usr/local/cuda/include
cupti_dir=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/lib/python3.14/site-packages/nvidia/cuda_cupti/lib
g++ -O2 -std=c++17 -shared -fPIC -pthread -I "$cuda_include" \
  poc_flashvep/sd_pdv_motivation_discovery/activity.cc -L "$cupti_dir" \
  -Wl,-rpath,"$cupti_dir" -l:libcupti.so.12 -o "$run_root/sd_activity_lean.so"
```

Pass `--profile cupti --activity-lib PATH` for a single-workload Clean/Profile/Clean comparison. Keep APC disabled. Do not interpret a diagnostic capture as qualified demand.

## Rebuild the review

```bash
"$native" -B -m unittest "$module.test_analysis"
"$native" -B -m "$module.analyze" --root "$run_root" --out "$run_root/review"
"$native" -B -m "$module.archive" --root "$run_root" --out "$run_root/review/sealed"
```

The TTS-PDV Method IV checkpoint is independent. This worktree does not advance it.
