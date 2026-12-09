# Phase II bounded follow-up protocol

These probes do not replace the three confirmation starts. Treat their results as development evidence.

## Load and memory

Use the same DFlash K15 W4 development requests for all layouts. Evaluate 3.50 and 6.00 req/s after the short Native P/DV calibration at 0.38–2.50 req/s. Use N128 and one matched seed. Do not call either offered load a sustainable capacity. Inspect actual arrival, outstanding work, SLO completion, and drain. Compare all four layouts on the same physical pair. Apply the same latency and SLO definitions as the confirmation.

The direct Native AR control uses the first sealed DFlash confirmation start's prompts, GPU pair, and arrival seed. Do not pool its single start with the three DFlash starts.

The higher-load development runs use a fresh 136-row manifest. The original planned development manifest had only 72 rows. The retry uses no confirmation inputs. To test a load-only rank change, run Native Agg and P/DV again at 0.90 req/s on these same prompts and physical devices. This follow-up is development evidence, not a new independent confirmation. The extra two-engine PV/D run uses the same higher-load manifest and arrival seed. It keeps the total configured KV allocation fixed and loads two Target replicas.

## Observer and interference

The short-answer 32K recovery uses the same real question inputs and the same stop policy as the previous attempt. It removes memcpy tracing and narrows the fixed window to 18 seconds. It keeps the 5% gate on the whole cohort. Show the in-window sensitivity separately. Do not treat a missing DMA record as zero communication.

The first DFlash K7/K15 comparison changed K alone, but the DMA collector could not resolve a peer endpoint in each run. Retain the original gate failures. Repeat the kernel measurement without DMA tracing. Add EAGLE3 K7 with the same workload and physical GPU pair. This comparison preserves each method's own draft algorithm. A shared K is not a shared computational cost.

Replay P+D, D+V, and P+V with a fixed work shape. Add a discarded settling interval to every arm, then record the same number of seconds before, during, and after colocation. Keep the earlier runs. Show p95 drift. If drift is large, treat the p95 ratio as diagnostic. Report mixed P/V latency for the fused batch. Do not split a fused forward into separate standalone latency values.

## Feature transport

Use both Native hidden-state transport variants in PV/D on identical DFlash W3 inputs and the same two GPUs. The required variant transmits every feature tensor used by the Drafter. The redundant-payload variant adds the final Target hidden state. It does not send all intermediate layers or change the proposal algorithm. Compare byte counters in measured windows and preserve the output IDs. Treat any failed observer gate as diagnostic for GPU timing.

## Next-step gate

Run independent confirmations of a new serving configuration only if a representative development arm beats the strongest matched baseline and preserves outputs. Do not expand to 3GPU or 4GPU merely because a short-run latency metric changes rank.
