# Discovery protocol

Test an opportunity before building a general runtime. Keep one Prefill GPU and one DV GPU. Keep both models on the DV GPU for every generation round after the one-time transfer.

1. Identify the producer, reader, and lifetime of each state.
2. Measure the affected work or the number of bytes. State whether the measurement is on the request path.
3. Compare with the strongest native feature that can do the same work.
4. Run a small correctness test before interpreting system performance.
5. Change the next candidate if the benefit is too small or the design already exists upstream.

Use `i1k512`, `i8k512`, and `i32k128` for the core state audit. Use synthetic shared-prefix prompts only for cache controls. The prompts come from the retained input-only banks. Do not publish their text or token IDs.

Use 16K/128 for the Prefill-heavy serving screen. Test 1.05, 1.45, and 1.80 requests/s first. Test higher rates around the constraint if every arm passes the initial points. Select the sustained rates before opening the separate `phase13hold` bank. Keep the 2-second, 10-ms/token, 100-ms-gap primary contract.

## Independent observations to check

| ID | Phenomenon | First falsification |
|---|---|---|
| E01 | A DV import can pad its first target query with invalid drafts. | Match the first schedule and commit. Test a scheduler that removes only import padding. Keep steady-state K. |
| E02 | A DV worker may reserve graph space for shapes that ordinary prompt import does not use. | Compare native graph inventories and HBM. Use the supported decode-only graph policy as the control. |
| E03 | A single prompt tail can require a full Target–Draft page to cross the link. | Vary the prompt remainder from zero to 15. Check actual NIXL bytes against the page formula. |
| E04 | The source can retain P pages after the Prefill reply while D waits for a free destination. | Observe the source acknowledgement and remote completion. Do not infer a capacity gain from residence time alone. |
| E05 | The Target cache and the Draft cache can become ready at different times. | Bound the benefit of independent readiness. Compare with early native write paths before implementing a second fence. |
| E06 | The send descriptor can track computed positions beyond the truncated committed output. | Extend Prefill to two committed tokens. Reject the unsafe descriptor. Test a clipped committed frontier without reading provisional positions. |

These checks test different causes. A shorter graph family is not the same as removing execution rows. A shorter wire descriptor is not the same as releasing a sender lease. Control E06 is a continuation diagnostic, not a proposed streaming policy.
