# PD–SD composability study

The primary experiment pairs native vLLM DP2 and 1P/1D across AR, EAGLE3 and DFlash on the same two H200s, prompts, open-loop arrivals, BF16 Target, output contract, maximum sequence length and HTTP client. Both SD architectures use the same chosen proposal budget for a given drafter. DFlash retains its trained block size. No routing intervention or custom verifier is involved.

## Measurement contract

Independent stage calibration starts at 48 GiB of allocated cache bytes per worker. The primary Qwen3-8B comparison uses 19,181 Target blocks of 16 tokens each, the smallest count reported by the three methods at that byte budget. The controller verifies each worker's physical block count. Aggregate and PD roles admit requests through their original scheduler. Practical high-memory arms use the same two devices and a common 0.90 memory fraction. Each arm chooses its best 4,096, 8,192 or 16,384 batch-token setting on 24 disjoint original LongBench sources at two shapes. Selection prioritizes 23/24 absolute Decode attainment on both shapes, total joint SLO count, then lower geometric mean E2E p95. Prefix reuse is off during the main grid. Separate APC-on arms record hits and verification acceptance.

The initial study matches cache capacity and the nominal batch budget. DFlash's native slot reservation reduces its effective Target budget, which is visible in the scheduler startup log. A separate native flag control matches 8,192 effective Target rows by providing the known extra draft slots, and holds the PD D worker at its original configuration. The paired context-only producer control retains the same Target budget. These comparisons expose the reserved-slot policy directly.

The controlled LongBench prompts preserve the previously frozen token and arrival traces for reproduction. The preparation code concatenates different source documents for length-controlled long contexts. Original LongBench, GovReport, GSM8K and HumanEval use separate prompts and allow EOS. The only added text for math and code specifies output formatting. End-to-end fixed output starts at 16 tokens. Independent P service may use one internal probe token.

The first controlled grid contains 16K/Fixed128 at 1.85 QPS and an output-only comparison with Fixed16 at the same rate. The original 2.60-QPS Fixed16 overload is separate. The frozen 4K rates are 5.9120 and 8.8680 QPS, 60% and 90% of the slower measured standalone AR P versus DP2 reference. Additional lengths and offered loads retain matched traces. Capacity-relative controls use each arm's own measured finite reference and receive no cross-architecture factorial estimate when rates differ.

The 16K trace contains 128 request occurrences and 123 distinct token sequences. The 4K trace contains 105 distinct sequences. Exact inputs, request IDs and unit arrival times are preserved across output-length arms. The N512 replay repeats the 128 sources under a different Poisson seed with APC off. A 64-request APC control uses 12 distinct source prompts and replays the same trace with caching off and on.

## Evidence and stop conditions

For a latency metric, retention is `(PD AR / PD SD) / (Agg AR / Agg SD)`. For goodput, improvement uses `SD / AR`. Absolute and paired deltas remain primary. The multiplicative reference and paired moving-block bootstrap are analytical tools. Neither alone attributes a cost to PD.

TTFT starts at planned arrival. E2E includes all client, admission, transfer and delivery waits. Positive delivery gaps omit the zero intervals from tokens delivered in one SSE event. Engine commits use the scheduler's monotonic clock. D-side CUDA events time Target, draft and sample scopes. Nested operations remain nested. NIXL counters describe reported physical transfers and do not allocate stage durations to individual requests.

The historical comparison thresholds are TTFT ≤5,000 ms, TPOT ≤33 ms and every observed token gap ≤34 ms. Denominators include failures. TPOT percentiles for Natural EOS use requests with at least two emitted tokens, while successful one-token requests have no observed stall and count toward attainment. CPU and device traces require a clean/observed/clean guard with maximum 5% latency perturbation and equal completed token counts. The one-token P stage uses TTFT p95, E2E p95 and completed request rate for this guard. Token-by-token agreement is evaluated against native restart variability. Candidate motivation uses independent restarts and robust effects at the tested loads.
