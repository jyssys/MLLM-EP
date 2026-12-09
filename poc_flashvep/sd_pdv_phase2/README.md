# SD-PDV Phase II

This campaign starts from Phase I commit `5c14be1d51`. It does not resume TTS-PDV Method IV.

The Native runner uses vLLM 0.32.0+cu129, NIXL 1.4.1, BF16, TP1, and the V2 scheduler. Run `serve.py` only under the GPU reservation helper. It starts loopback-only HTTP servers.

## Placement rules

- `agg` uses two independent native replicas. Each GPU runs all stages.
- `pd` keeps Native NIXL prefill and decode workers. The prefill worker can initialize Draft state.
- `pv_d` puts Target weights and Target KV on the first GPU. The second GPU runs the native Drafter with persistent Draft KV.
- `pd_v` moves Target KV to the verification GPU with NIXL. The prefill GPU runs Draft proposals. The NIXL consumer registers each cache descriptor with its actual device.
- `pv_d2` uses two independent PV/D replicas on the same two GPUs. It reduces the KV allocation per replica. It does not share Target weights across processes.

The split runner supports dense text requests and the pinned draft models. It does not support APC, LoRA, or distributed TP/PP. It preserves the native rejection sampler. Test results for greedy output do not establish stochastic equivalence.

`placement.py` does not re-prefill full prefixes per round. The two devices use the same logical block IDs. A round sends the current input and the accepted/rejected state. The remote native speculator reads its persistent cache and returns proposed token IDs.

## Evidence rules

1. Pair the arms by model, K, input hash, seed, QPS, and physical GPU set.
2. Keep the SLO from Phase I. Include all offered requests in the SLO denominator.
3. Require valid completion and exact regenerated output for correctness promotion.
4. Separate measured device time from host latency and NVML utilization.
5. Do not assign initialization, mixed batches, sampling, or unclassified time to P, D, or V.
6. Classify replay results separately from live serving.

The core demand shares divide exclusive stage time by the union of kernel intervals on each GPU. The denominator includes all recorded stages. It does not add DMA or count overlapped time twice.

Use the fixed 12–37 s observation window unless the run receipt specifies another window. The full Clean/Profile/Clean gate uses TTFT p95, TPOT p95, E2E p95, and committed-token throughput. Both observer deviation and clean drift must be at most 5%. Require exact outputs and no dropped records. The short-window request subset is a sensitivity check. It is not the whole-cohort gate.

## Reproduction

The raw root is `/home/esjung/external/sd-pdv-phase2-20261210`. Each lease JSON records the command and physical GPUs. Each layout directory contains the engine plan and cohort receipts. Use its `invocation.json` and `plan.json` to repeat one arm.

Build the collector against the pinned Runtime's CUPTI library.

```bash
g++ -O2 -std=c++17 -shared -fPIC -pthread -I /usr/local/cuda/include \
  poc_flashvep/sd_pdv_phase2/collector.cc -L "$cupti_dir" \
  -Wl,-rpath,"$cupti_dir" -l:libcupti.so.12 -l:libcuda.so.1 -o "$run_root/build/sd2_mapped.so"
```

To review complete receipts, run `python -B -m poc_flashvep.sd_pdv_phase2.review --runs "$run_root/runs" --out "$run_root/review"`.

The published `artifacts/` directory keeps aggregate CSV and JSON files. Use `--release` to regenerate a compact profile summary with representative device excerpts. The raw index locates the full server logs, request receipts, profiler records, and manifest hashes on the experiment host. Use `reservations.csv` to find the exact scoped launch command, CPU affinity, and GPU IDs. Use a new run directory and new ports for a new measurement.

The short-answer QA capture uses `SD2_CUPTI_KERNEL_ONLY=1` with `SD2_CUPTI_DRIVER_ONLY=1`. It omits copy records. The feature and overlap captures keep peer-copy recording on.

MineDraft uses its own vLLM 0.9.2 environment. Use `mine_online.py` for its native asynchronous process client. This ingress path is not HTTP. It obtains exact output IDs without requesting log probabilities.

The figures and final report must identify unavailable or unqualified tests. Do not infer a capacity crossover from input length, acceptance, or a single-latency improvement.
