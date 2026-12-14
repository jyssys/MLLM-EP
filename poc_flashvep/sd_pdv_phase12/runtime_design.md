# Native runtime prerequisite audit

The pinned V2 runner calls `execute_model`, then `sample_tokens`. The latter
verifies candidates, writes the committed state, and invokes the proposer.
Different request groups can be logically independent. Their existing GPU
buffers and graph captures are not automatically independent.

- The CUDA graph manager obtains a process-wide graph pool by default. Do not
  overlap native captures from a shared allocator pool without a lifetime proof.
- A DFlash proposal rewrites slot maps used by the runtime's `BlockTables`.
  EAGLE3 also reuses Target input buffers during its first proposal step.
  Separate streams do not prevent these writes from racing a Verify replay.
- Preserve the full Verify batch or measure what splitting costs. A faster
  isolated pair does not imply a faster round for the original combined batch.
- Keep one admission budget and explicit ownership of each KV block generation.
  Delay release, reuse, and cancellation cleanup until the owning stream's
  completion event permits it. Do not start a same-request Draft early.
- Qualify any grouped CUDA graph on stable addresses. Distinguish graph-private
  allocations from request-private state. Verify parity after rollback and after
  a cancelled request's blocks return to the allocator.

The offline harness uses independent native runners to avoid these races.
The production scheduler and ready queues need a separate implementation after
the physical gate. The offline fixture must not run as an online worker.
