# Producer state specialization

The tested layout uses one Prefill GPU and one DV GPU. The prefill request returns an existing NIXL descriptor. DV imports the registered state. DV runs all subsequent Draft and Verify work locally. The candidate does not change model weights, KV page layout, DV K, or the request output contract.

## Controls and candidate

- `native` uses the retained Graph-enabled vLLM V2 path.
- `eagle_zero` requests zero new Draft tokens on eligible Prefill batches. It keeps the full Draft prefill forward.
- `eagle_sync` also skips a Draft LM-head projection and sample that the producer does not consume. It keeps the rest of the native Draft prefill, including the KV update.
- `eagle_sink` keeps the EAGLE3 feature projection, shifted token input, input norms, packed QKV projection, RoPE, and KV write. It omits the subsequent Draft attention read, output projection, MLP, and sample on eligible batches.
- `eagle_sink_aligned` also matches the native input padding, static input storage, and forward context. It is a separate state diagnostic.
- `eagle_native_prefix` reuses the native Draft computation up through its existing KV update. It stops at that update. It does not recompute the cache with a separate model path.
- `dflash_context` writes DFlash context KV without the producer's Draft query. Recent vLLM provides this mechanism. The local test does not reproduce all upstream weight and workspace changes.

The EAGLE writer supports the single-layer BF16 TP1 checkpoint with Llama attention. The target is Qwen3. That does not make the draft attention class Qwen3 attention. The producer does not use the candidate for actual decode batches, multimodal input, or synthetic capture calls. The retained steady-state DV execution does not call the producer writer.

The native prefix exit requires a separate KV update and no post-prefill hook. It runs only for pure producer Prefill shapes above the configured graph capture size. The active contract does not consume the Draft attention result, later hidden state, or proposal. All other batches keep the native path. The prototype uses a guarded Python exit from the update. A production version should expose this boundary as an explicit runner mode.

A multi-layer drafter can need the output of an early layer to write later layers' KV. The single-layer check protects against this dependency. The dedicated P contract also makes terminal Prefill outputs unnecessary. Some intermediate Prefill chunks could permit related work elimination in Agg. This study does not measure that alternative.

## State and scaling

The consumer still reads Target and Draft pages through the existing connector. The optimization does not require a fixed P/DV pair. If qualified, each P worker can use the same writer. Recalibrate P service demand before reusing the worker allocator. Do not infer a capacity shift from component time. No 3–8 GPU result is part of this phase.

Compare exported Draft KV with the native prefill-only state. Check exact generated tokens against independent TP1 Target AR runs. These checks answer different questions. Target verification can preserve generated tokens even when the Draft state differs. The direct writer and its aligned variant did not pass the bitwise test. The native prefix exit passed in the sampled scope. This does not qualify stochastic sampling or other checkpoint families.
