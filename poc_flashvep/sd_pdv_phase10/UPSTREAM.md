# External implementation audit

| System | Primary source | Source pin | Initially supported path |
|---|---|---|---|
| MineDraft | [Paper](https://proceedings.mlr.press/v306/tang26w.html), [repository](https://github.com/electron-shaders/MineDraft) | `272c8556797495fe9c9f6a3008337bcd5cc2d031` | vLLM 0.9.2 V0 plugin. The official hardware example uses TP4 Target and one separate Draft GPU. The reported mechanism overlaps two groups of requests. |
| StarSD | [Paper](https://arxiv.org/abs/2601.21622), [repository](https://github.com/NICE-HKU/StarSD) | `3a661436ca123c273d983e2963e70b9c3dabc837` | One shared Draft process and separate Vicuna/EAGLE clients. Verify actual dispatch instead of inferring merged batching from the topology. |
| SwiftSpec | [Paper](https://arxiv.org/abs/2506.11309), [repository](https://github.com/ByteDance-Seed/SwiftSpec) | `d1697270050fb184d0b270f83592d30523ae64a0` | The public example uses a single request, AWQ weights, TP-specific checkpoints, and custom kernels. |
| SPECTRE | [Paper](https://arxiv.org/abs/2605.08151), [author's SGLang PR](https://github.com/sgl-project/sglang/pull/22272) | `1a8520879c53462b7ac1861d3aad7de4bf5860d4` | The public PR is closed without merge. Pin its head separately. Account for both the main and secondary workloads. |

Only common-platform arms with the same checkpoint, algorithm, precision,
runtime, physical GPU count, and request contract enter the matching ranking.
A smoke test or a mechanism port does not satisfy that gate. StarSD upstream
source lacks a recorded redistribution license at this pin. Do not add it
to the release. The raw archive records configurations and compatibility
changes for independent reproduction.

## Harness boundaries

- **MineDraft.** Use the original plugin and an isolated vLLM 0.9.2 V0
  environment. Pass one extra physical device for Draft. The first TP2
  start enabled both TETRIS and parallel Draft/Verify in the log. It failed
  during Target KV allocation before serving. The next start sets a smaller
  explicit KV block count. A start flag is not evidence that TETRIS ran
  on a completed request. Keep the Eager reference separate from the
  reduced-sequence diagnostic, where the selector logger records actual
  invocations. Only the diagnostic uses the one-line instrumentation patch.
- **StarSD.** Use the released Vicuna/EAGLE path. The raw compatibility
  patch only locates cached model and tokenizer files. A Target instance
  serves one sequence at a time. The inference loop dequeues a client
  task and invokes that client's Draft work before it dequeues another
  task. A shared process is not a merged Draft batch. The original
  depth change remains active. The harness compares full returned tokens
  with the same Target's autoregressive kernels. The first start used a
  separate Hugging Face AR diagnostic.
- **SwiftSpec.** The local Python 3.10, PyTorch 2.5.1+cu124, and
  FlashAttention 2.7.3 environment uses the host CUDA 12.8 toolchain.
  The public Git tree does not include a CUTLASS gitlink at the declared
  path. The compatibility build pins CUTLASS v3.8.0 at
  `afa1772203677c5118fcd82537a9c8fefbcc7008`. The raw patch records
  the include path, half overload, and initializer diagnostic fixes.
  The reference uses the public DeepSeek-Coder 6.7B and 1.3B checkpoints
  with the official AWQ calibration and independent TP conversion.
  The CPU import check hid all CUDA devices. FastChat's local MT-Bench
  loader imports its optional judge clients. The isolated environment
  uses `anthropic==0.31.2` and `distro==1.9.0` to resolve that import.
  The wrapper keeps the official script directory on the search path.
  The first TP conversion stopped at an unused `StreamGenerator` import.
  The repository does not contain the imported module. The compatibility
  retry removes that import, not any conversion or inference operation.
  That retry reached NCCL and found that two ranks selected the same
  device during rendezvous. The isolated converter now sets its
  existing local rank device before it initializes NCCL.
  That change allowed both converted checkpoints to finish. The first
  inference command used only one width per depth and omitted the root.
  The final reference uses the upstream width rule and reuses the
  checksummed TP2 Target and TP1 Draft rank files.
  The Draft rank completes graph capture and then exits with SIGSEGV.
  No query record or comparable serving measurement is available.
  It does not call an online judge or change the speculative model.
  It uses MT-Bench questions from EAGLE at
  `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b`. This is a scoped
  single-query reference, not a reproduction of the paper's 33B or
  70B scale results or a sustained multi-user service.
- **SPECTRE.** Use the pinned PR head, Python 3.10, PyTorch 2.9.1+cu128,
  and the local ZeroMQ C++ extension. The two-service harness sends
  independent arrival streams to the main Target and the secondary
  service. Its two-GPU AR arm also runs both services. Do not ignore
  the secondary service in throughput or GPU accounting.

## Common-platform Tensor Parallel references

The two families are pure Agg+TP and PV/D with one TP Target group and
one dedicated Draft GPU. TP2 arms use the frozen Native model and scheduler
parameters. Verify both Draft methods against independent same-TP
Target-only AR starts. Match K, GPU IDs, prompt bank, and arrival trace when
scoring an online comparison. Keep TP4's previously observed AR instability
separate from correctness of the remote Draft path.

The request-associated CUPTI capture only supports TP1. The bounded TP2
Nsight capture instead records physical kernels, identifiable collective
names and their intervals. It uses the GPU visibility order of the actual
worker process to map local device ordinals. A short physical capture
is not a causal per-request D/V accounting measurement. Require matching
clean/profile/clean output and latency checks before labeling it qualified.
