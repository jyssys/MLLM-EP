# Phase II failure audit

Raw paths are relative to `/home/esjung/external/sd-pdv-phase2-20261210`. This document records failed attempts. It does not promote failed runs to performance evidence.

## Profiling

| Attempt | Finding | Action |
|---|---|---|
| Phase I full API collection | The three main traces retained stage attribution. The measurement gate rejected the latency change or output mismatch. | Set a fixed observation interval. Preserve the full gate. |
| Phase I selective API activity | The three lean traces lost stage attribution. | Subscribe to CUDA launch callbacks. Match their correlation IDs to device records. |
| `runs/A1_window` | The 25-second window still reported dropped records. Observer TTFT p95 rose by 248.86%. | Increase buffer capacity. Prepare the collector before timing. Write records after the cohort drains. |
| `runs/A2_window` | The maximum observer deviation was 6.66%. The output IDs matched. | Keep this run diagnostic. Repeat with launch callbacks. |
| `runs/A3_window` | The maximum observer deviation was 6.98%. The output IDs matched. | Test launch callbacks and deferred collection output separately. |
| `runs/A3_callbacks` | E2E p95 changed by 5.24%. This exceeds the 5% gate. | Retain the record. Defer synchronization and output to the end of the cohort. |
| `runs/ind_k12_capture` | The graph and device records support stage attribution. The observer changed E2E p95 by 7.96%. | Do not claim its 69.17% Draft share as a qualified result. Test K8 separately. |
| `runs/p32_short_stable` | The short-answer QA cohort kept the same outputs. The observer changed TTFT p95 by 5.11%. | Test an 18-second kernel-only window on the same short-answer task. It passed the full-cohort gate. Keep the previous window diagnostic. |
| `runs/dflash_w4_medium_split_retry/pd` | The observer deviation was below 1%, but standalone TTFT p95 varied by 6.03%. | Keep this result diagnostic. Use the qualified low-load capture for the Verify-heavy case. |
| `runs/dflash_feature_required` and `runs/dflash_feature_full_payload` | Both scopes recorded peer bytes and kept the output IDs. Both failed the full observer gate. | Report the byte contrast as diagnostic. Do not claim a device-time speedup. |
| `runs/dflash_k_compare_7` and `runs/dflash_k_compare_15` | Both passed the latency and token gates. The receiver's CUPTI DMA records contained a peer endpoint outside its single visible CUDA context. | Do not assign peer bytes to a guessed device. Repeat the kernel comparison with an explicit kernel-only collector. |
| `runs/k_kernel_dflash_7` and `runs/k_kernel_dflash_15` | In the first kernel-only NIXL run, the receiver reported a fatal CUDA launch error. The second run timed out in the profiled cohort. | Retain the completed clean arms and the failed captures. Use Agg to check K without the cross-process KV path. |
| `runs/k_agg_dflash_7` and `runs/k_agg_dflash_15` | Both completed with matching K7/K15 output IDs. TTFT p95 observer deviations were 8.67% and 7.91%. | Do not promote either K-only comparison to qualified device demand. Keep the measured work counters. |

The short observation window does not relax the whole-cohort observer gate. The gate uses committed output tokens, not proposed tokens.

## MineDraft

The official HTTP run used `disable_logprobs=False`. One request reproduced the Phase I error in `runs/mine_original_single`. The representation scorer returned token tensors with an empty `SamplerOutput.outputs` list. The selected path did not reconstruct that list before output processing.

Setting `disable_logprobs=True` selects the released token-ID serializer. With this option, the in-process API reached a separate trace ID error in `runs/mine_async_64`. The trace lookup used a sequence ID instead of a request ID. A one-line lookup change exposed a separate KV block lookup error in `runs/mine_async2`. These runs did not qualify.

The process client uses the V0 engine loop behind the HTTP server. It kept the original output serializer and returned raw IDs to the harness. The first successful client attempt lost a report field in the harness, not token work in the engine. The fixed harness completed 64/64 at 1.35 req/s in `runs/mine_mq_n64`. This run uses the open-loop engine client. It is not an HTTP result and does not establish an SLO gain.

## Split Native runtime

- `pv_smoke1` and `pdv_smoke1`: both placed model weights and cache views on their assigned GPUs. A worker-level restriction rejected vLLM's own stochastic warm-up. The next attempt kept Native sampling and used greedy measured requests.
- `eagle_device_smoke`: a memory-profile call entered before block tables existed. The split runner now checks the initialized state.
- `eagle_device_smoke2`: CUDA graph capture found a device mismatch. The process-wide RoPE cache did not use device IDs in its keys. The split loader now scopes its RoPE cache.
- `eagle_device_smoke3`: an old compiled artifact expected a different graph input. The next run used an isolated compilation cache.
- `eagle_check16`: all sampled output IDs matched, but split EAGLE3 accepted too few tokens. The split graph did not refresh the remote attention input buffers. `eagle_stage16` reproduced Native SD round and acceptance counts after the fix.
- `AR_check16`: configuration validation rejected the per-request SD metrics flag without speculation. `AR_check16_retry` omits that flag for AR.
- `replay_P_D`: the colocated Prefill interval had 27 measurements. This misses the minimum of 32. `replay_P_D_long` uses a longer interval and retains the same shapes.
- `ind_round_cancel2/pd_v`: the NIXL handshake listener could not bind port 38401. Only this owned attempt was stopped. `ind_round_cancel_pdv` used a separate port below the ephemeral range and completed the state tests.
- The first high-load dispatch had 72 manifest rows and needed 136. Manifest validation stopped it before any model worker started. The retry uses a new development manifest that excludes evaluation samples.
- The initial P+D and P+V replay had large standalone P p95 drift. The settling runs hold the stages active for 2.5 seconds before recording each arm. They preserve the same replay boundaries.

Some API logs show engine shutdown errors after the last response. A shutdown error does not establish an in-window failure. The per-arm receipts retain the offered count, completion status, and timing window.
