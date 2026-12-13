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
