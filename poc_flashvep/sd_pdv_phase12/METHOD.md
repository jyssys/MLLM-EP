# Selective Intra-GPU Speculative Pipeline

The proposed pipeline retains one Prefill stage and co-locates Draft and Verify
on each DV worker. For independent groups A and B, overlap `V(A)` and `D(B)`.
The next `D(A)` waits until `V(A)` resolves rejection and updates request state.
The design does not transfer recurrent D/V state between GPUs.

The campaign tests the physical condition before it changes the scheduler.
Two native V2 model runners on one H100 build the actual Qwen3-8B KV state and
candidate lists. The replay pauses the two independent request groups at the
stage boundaries. It invokes the native Draft proposal routine and the native
Verify graph followed by the rejection sampler. The fixture does not bypass
attention or replace native kernels with a synthetic GEMM.

The two runners retain different CUDA graph pools, KV allocations, and workspaces.
The fixture duplicates model allocations. It is not a serving implementation or
an estimate of production memory overhead. The common-pair comparison excludes
CPU admission, NIXL handoff, and client delivery. It does not measure TTFT or TPOT.

If a qualified physical candidate passes the gate, an online controller may use
a shape table. It must also check isolation, batch preservation, and streaming
slack. The default action remains native sequential execution. See
[the runtime design](runtime_design.md) for the prerequisites.
