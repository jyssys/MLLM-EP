# Candidate registry

Use [the machine-readable registry](results/candidate_registry.json) for the final states. The [headroom table](results/candidate_headroom.csv) keeps structural bounds, physical components, and serving results in separate rows.

| ID | Trigger | Falsification |
|---|---|---|
| A1 | The producer can transmit BF16 Draft KV or fused context features. | Replay both representations with the real DFlash weights. Include destination reconstruction. Do not equate a smaller packet with a faster handoff. |
| A2 | The EAGLE3 producer computes attention, an MLP, and predictions that a KV-only consumer contract does not use. | Compare the direct writer, the native prefix exit, and the K=0 native synchronization control. Check both KV bits and generated output. |
| A3 | DFlash already separates context KV production from the Draft query. | Compare the pinned context-only writer with vLLM's documented flag. Report previously supported behavior as upstream. |
| B1 | Prefill and DV have different execution needs even when they load the same model. | Measure distinct storages on both roles. Verify that a weight or graph is unreferenced before removing it. Do not count possible HBM savings as measured. |
| C1–C3 | A DV prefix hit can avoid importing both Target and Draft KV. | Reset both caches, then warm them with the same prefix bank. Compare native APC on and off. Do not invent a partial Draft hit if the runtime uses one cache group. |
| D1 | Prefill can advance the transition to a later committed position. | Compare original and clipped descriptors in a short continuation. Account for any buffered output. Do not rank serving from this diagnostic. |
| E01 | The first DV query can contain invalid placeholder Draft tokens. | Trace the first imported request. Test one-query scheduling with ordinary graphs, variable graphs, and dual-width graphs. |
| E02 | A DV worker can reserve graph storage for unused Prefill shapes. | Measure default graph capture and the native decode-only graph option. Check total reserved memory independently. |
| E03 | A fractional tail can transfer a complete page. | Sweep input remainder modulo 16. Measure actual NIXL bytes before calculating an upper bound on removable bytes. |
| E04 | The producer can hold pages after returning the descriptor. | Join sender acknowledgement to the same request. Compare with native NIXL lifetime and push designs. |
| E05 | The local Draft cache write precedes work whose outputs do not cross the role boundary. | Interrupt the single-layer native Draft pass after its write. Check that the existing producer contract ignores the missing outputs. |
| E06 | The advertised computed frontier can exceed the committed frontier in a continuation. | Check the descriptor and committed tokens on the same request. Clip only the diagnostic path. |

E01 and E02 change different parts of execution. E03 changes transfer granularity, whereas E04 changes lifetime. E05 operates on the producer's computation. E06 is a correctness check on the boundary, not a new serving policy.
