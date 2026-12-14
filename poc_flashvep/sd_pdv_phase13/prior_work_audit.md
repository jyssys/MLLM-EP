# Prior work evidence index

See [Upstream](UPSTREAM.md) for source links and comparisons. The strongest controls differ for each candidate.

- Use DFlash context-only prefill as the closest existing producer specialization. It can omit the query pass without moving recurring D/V.
- Use the EAGLE3 K=0 synchronization control to separate the removal of sampling from the removal of attention and the MLP.
- Compare the native prefix exit with [vLLM PR #74054](https://github.com/vllm-project/vllm/pull/74054). That patch retains the Draft forward and avoids sampling at K=0. The tested exit also omits computation after the KV write on eligible dedicated producer batches.
- Use native APC and NIXL suffix transfer for prefix reuse. The source demonstrates coupled Target and Draft reuse in the tested layout.
- Compare a one-query import with documented EAGLE fallbacks. SGLang can send first-round proposal information. vLLM Neuron documents a one-token import fallback.
- Compare frontier shifts with elastic PD. A different handoff position alone is not a new speculative mechanism.

These sources establish mechanism similarity. No external benchmark fixes a local candidate's latency, correctness, or novelty status by itself.
