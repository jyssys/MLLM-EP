# PD + Prefill Acceleration: 런타임 지원 및 선행연구 감사

확인일: 2026-12-03 KST. 증거: `SOURCE_AUDIT`, `STRUCTURAL_ACCOUNTING`, `HISTORICAL_RESULTS`. 이 문서는 새로운 GPU 실측을 포함하지 않는다. 공식 문서의 지원 표시를 이 서버의 정합성 통과로 간주하지 않는다.

## 실행 우선순위

1. Qwen3.5-9B BF16의 동일 체크포인트에서 Agg와 물리적 PD를 먼저 비교한다. Gated DeltaNet(GDN)을 끈 가상 기준선을 만들지 않는다.
2. DeepSeek-V2-Lite-Chat BF16에서 실제 P-side PCP와 NIXL을 조합한다. 별도 프로세스에서 D가 상태를 수신하는지 확인한다.
3. Dense APC와 지원되는 Attention Backend를 인과 대조군으로 사용한다. 이후 Hybrid APC에서 Attention KV와 Recurrent State의 실제 재사용 범위를 분리한다.
4. Track B는 `BLOCKED_MEMORY` 또는 `BLOCKED_SUPPORT`로 분리한다. 규격에 맞는 Native Sparse PD를 확인하기 전에는 성능 `NO_GO`를 부여하지 않는다.

## 서버와 공식 런타임

서버는 H100 SXM 80GB 8개와 Driver 570.211.01을 사용한다. GPU당 보고된 HBM은 81,559 MiB다. GPU 간 연결은 NV18이다. 이 서버에서 찾은 기존 vLLM 환경은 아래와 같다.

| 범위 | 확인한 내용 | 판정에 필요한 추가 근거 |
|---|---|---|
| 로컬 vLLM | `0.26.0+cu129`와 PyTorch `2.11.0+cu129`가 설치되어 있다. NIXL 소스에 Hybrid State 전송 경로가 있다. | 실제 동일 체크포인트 P/D Startup, 출력 비교, KV와 State 수신 기록이 필요하다. |
| 로컬 vLLM 별도 환경 | `0.29.0`의 PyTorch는 `2.13.0+cu130`이다. 해당 소스에는 PCP Producer와 NIXL Metadata가 있다. | 설치된 파일은 CUDA 동작을 증명하지 않는다. Driver 호환성과 실행은 별도 Gate다. |
| [공식 vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) | 2026-11-16 UTC 공개. 기본 Docker Build는 [CUDA 13.0.3](https://github.com/vllm-project/vllm/blob/v0.34.0/docker/Dockerfile)을 사용한다. | [설치 문서](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)는 R570에서 CUDA 13 호환 모드를 설명한다. 기존 Driver만으로 불가능하다고 단정하지 않는다. 이 감사는 호환 환경을 설치하거나 GPU에서 시험하지 않았다. |
| [공식 SGLang v0.5.23](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) | 2026-11-02 UTC 공개. [PD 가이드](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)는 Mooncake 전송을 설명한다. | SGLang의 해당 모델과 CP·PD 조합을 이 서버에서 확인하지 않았다. 각각 지원한다는 표현은 동시 지원을 뜻하지 않는다. |

[vLLM v0.34.0 NIXL 호환표](https://docs.vllm.ai/en/v0.34.0/features/nixl_connector_compatibility/)는 Dense, MLA, Sparse MLA, Hybrid SSM의 기본 PD를 지원한다. Hybrid State에는 Hybrid Memory Allocator(HMA)가 필요하다. HMA는 P/D Block Size가 같아야 한다. Hybrid 경로는 Cross-layer Block Packing을 지원하지 않는다. 문서상 Hybrid의 서로 다른 TP 크기는 한 크기가 다른 크기의 정수배일 때 지원한다. 이 지원은 해당 체크포인트의 State 정합성을 대신하지 않는다.

[vLLM PCP/DCP 문서](https://docs.vllm.ai/en/v0.34.0/serving/context_parallel_deployment/)에서 PCP는 Prompt Query를 GPU에 분산하는 축이다. DCP는 Decode용 KV를 Context 축으로 분산하는 별도 축이다. [NIXL 공개 소스](https://docs.vllm.ai/en/v0.33.0/api/vllm/distributed/kv_transfer/kv_connector/v1/nixl/)는 PCP를 Producer로 제한한다. P의 PCP 전송과 D의 DCP를 섞지 않는다. MLA의 TP는 KV를 복제할 수 있다. 따라서 TP 수만으로 실제 KV 전송량을 계산하지 않는다.

[NIXL 사용 가이드](https://docs.vllm.ai/en/v0.34.0/features/nixl_connector_usage/)의 `kv_load_failure_policy=fail`을 지원하는 실행에서는 고정한다. D 내부 재계산이 성공한 P/D 전송으로 집계되는 것을 막는다. P-local Cache Hit, D-local Cache Hit, Remote Load와 실제 계산된 Suffix를 따로 기록한다. 첫 토큰 소유권과 모든 양의 전달 Gap을 확인한다. [공식 vLLM PD 가이드](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-09-29-disaggregated-serving-guide.md)의 프록시는 P에 `max_tokens=1`을 먼저 보낸다. 프록시가 P 출력 전달을 보류하면, Transfer는 첫 토큰 생성과 별개로 Client TTFT에 포함될 수 있다. 실제 Client Timestamp로 이를 판정한다.

## 모델과 메모리 Gate

`STRUCTURAL_ACCOUNTING`. GPU 한 개의 보고 용량은 85,520,809,984 B다. 4개는 342,083,239,936 B다. 8개는 684,166,479,872 B다. 아래 값은 고정 Revision의 공식 Hugging Face Registry에서 확인한 Safetensors 파일 크기의 합이다. 파일 헤더와 일부 미사용 가중치가 포함될 수 있다. Shard 크기를 균등하게 나눈 추정의 실제 Rank 최대치는 더 클 수 있다. Workspace, Graph Pool, CUDA/NCCL Context, Runtime Memory, KV, Index, State 및 Fragmentation은 별도다. 파일을 다운로드하거나 로드하지 않았다.

| Track | 체크포인트 및 고정 Revision | 파일 크기, 형식 | 현재 판단 |
|---|---|---:|---|
| A | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | 19,306,310,880 B, BF16 주 가중치 | 그룹당 H100 1개에 Weight 공간을 확보할 수 있다. 32 Layer 중 8개는 Full Attention, 24개는 GDN이다. |
| A | [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7) | 162,659,161,528 B, BF16 | 그룹당 2개는 Weight를 균등 분할해도 Rank당 약 3.90 GiB만 남는다. 4P/4D에 앞서 State와 Workspace 용량을 확인한다. |
| A | [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/e1df551a447157d4658b573f9a695d57658590e9) | 98,248,224,120 B, BF16 주 가중치 | 그룹당 H100 2개 이상이 필요하다. Kimi Delta Attention과 MLA의 PD 정합성을 따로 확인한다. |
| A | [Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c3174f68ad409e1c2aa60daeb46e32d1c606) | 63,156,694,272 B, BF16 주 가중치 | Weight 기준 H100 1개에 약 20.83 GiB가 남는다. Mamba2·Attention 혼합 모델이다. 모델별 Connector와 Cache Gate는 별도다. |
| C | [DeepSeek-V2-Lite-Chat](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/tree/85864749cd611b4353ce1decdb286193298f64c7) | 31,413,626,576 B, BF16 | 동일 모델의 과거 PCP 실측과 연결할 수 있다. 현재 H100의 물리적 PD PCP는 별도 확인이 필요하다. |
| B | [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6) | 689,483,049,129 B, Native FP8 및 BF16 | `BLOCKED_MEMORY`. 전체 파일 세트가 8개 HBM의 합을 넘는다. MTP를 제외해도 독립 P/D 상주에 필요한 두 복제본은 불가능하다. Native FP8 사용은 별도 승인 대상이다. |
| B | [GLM-5.3-Flash BF16](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/f9fed3bbc82291073373d67452e9f25317ef7577) | 642,652,070,880 B, BF16 | `BLOCKED_MEMORY`. DSA와 KDA를 지원하는 원본 모델이다. 4P/4D에서는 Weight만 균등 분할해도 Rank당 149.63 GiB다. |
| B | [GLM-5.3-Flash Native FP8](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 328,337,455,672 B, FP8 및 BF16 | 승인되지 않은 Precision이다. 4P/4D에서는 Weight Size 기준 Rank당 약 3.20 GiB만 남는다. 실측 용량이나 실행 성공을 뜻하지 않는다. |
| B | [Qwen3.8-Flash-Next BF16](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 360,000,192,888 B, BF16 | Native QSA와 GDN을 포함한다. GPU 전량 상주는 `BLOCKED_MEMORY`다. PLE N-gram Table의 CPU Offload를 쓰는 정확한 Dual BF16 경로는 이 환경에서 `BLOCKED_SUPPORT`다. |
| B | [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1) | 159,617,149,040 B, 원본 혼합 저정밀 Weight | 파일 크기만 보면 두 복제본은 배치 범위에 들어온다. 비-BF16 원본 체크포인트는 사전 승인 대상이다. 가중치를 임의로 변환하지 않았다. |
| B | [MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B/tree/3a8dfed9c79a45e07dbff95bcd49d792343fa1a3) | 16,370,541,568 B, BF16 | InfLLM v2 Sparse는 원본이 제공한다. [공식 배포 가이드](https://openbmb.cn/docs/en/guides/minicpm-text/minicpm4.1-and-minicpm4/deploy)에서 vLLM과 SGLang은 Dense 전용이다. Transformers 및 CPM.cu Sparse의 물리적 PD를 확인하지 못했다. `BLOCKED_SUPPORT`. |
| B | [Tencent Hy4-flash](https://huggingface.co/tencent/Hy4-flash/tree/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e) | 440,521,065,214 B, BF16 주 가중치 | Checkpoint는 Sparse IndexPool을 지원한다. GPU 전량 상주는 `BLOCKED_MEMORY`다. Engram Table을 제외한 별도의 Offload PD 경로는 검증하지 않았다. |

공식 GLM-5.3-Flash [vLLM Recipe](https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3-Flash.yaml)는 H100에서 BF16 KV와 TP4 P/D를 사용한다. 이 Recipe의 MTP는 이번 규격에서 제외한다. [SGLang Recipe](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)는 Mooncake가 DSA KV와 KDA State를 전달한다고 명시한다. 해당 Recipe는 CP와 PD를 동시에 켜지 않는다. Host 지원을 확인하기 위해 미지원 조합을 억지로 실행하지 않는다.

Qwen3.8-Flash-Next 공식 [모델 설명](https://github.com/QwenLM/Qwen3.8-Flash-Next)과 [vLLM Recipe](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.8-Flash-Next.yaml)는 51B PLE Table의 CPU Offload를 설명한다. 해당 Recipe의 H100 검증은 FP8, TEP8이다. [TensorRT-LLM 가이드](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/deployment-guide/deployment-guide-for-qwen3.8-flash-next-on-trtllm.md)는 QSA Index와 GDN·PLE State를 Python NIXL로 전달하는 PD를 설명한다. 이 근거는 로컬 BF16의 4P/4D 성공을 보장하지 않는다. GLM-4.7-Flash와 DeepSeek-V2-Lite는 이 감사에서 Learned Sparse Index를 검증하지 못했다. Dense 또는 MLA Tiny 모델을 DSA 대체로 표시하지 않는다.

DeepSeek-V3.2의 [고정 Config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json)는 61 Layer와 Index Top-k 2,048을 정의한다. Logic Byte 예시: 압축 MLA의 512+64개 값에 BF16을 가정하면 토큰당 70,272 B다. 공유 Index Key의 128개 값이 Layer마다 있고 8-bit 또는 16-bit라면 각각 토큰당 7,808 B 또는 15,616 B다. 실제 Cache dtype, padding, scale, block, rank 복제 및 transfer staging은 해당 Runtime에서 측정해야 한다. 이 값으로 물리적 P→D Byte나 속도를 보고하지 않는다.

## 선행연구와 최소 대조군

| 근거 | 확인한 범위 | 이번 PoC의 중복 경계 또는 대조군 |
|---|---|---|
| [DistServe, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | Prefill/Decode를 분리하고 단계별 자원 및 Parallelism을 조정한다. [저자 코드](https://github.com/LLMServe/DistServe)와 [Artifact](https://zenodo.org/records/11180635)를 공개했다. 코드 License는 Apache-2.0이다. | P:D 비율 또는 배치 정책을 고쳐 해결되면 새 실행 메커니즘으로 간주하지 않는다. |
| [OSplit v1, 2026-11-21](https://arxiv.org/html/2611.28760v1) | H100의 vLLM 0.26 및 GB300의 vLLM 0.32에서 P/D 처리율을 예측한다. H100에서 Llama 8B와 Qwen3-30B의 6개 Split 조건을 비교한다. | P:D Capacity를 재배분해야 하는 현상에는 강한 기존 근거가 있다. 이 논문의 H100 비교는 합성 길이와 EOS 무시를 사용했다. Hybrid Cache/State의 Online Tail Gate를 대신하지 않는다. |
| [Mooncake v5](https://arxiv.org/abs/2407.00079) | KV 중심 배치와 다단계 메모리, Admission, Transfer를 함께 다룬다. [공개 코드](https://github.com/kvcache-ai/Mooncake)는 Apache-2.0이다. | Mooncake Connector를 켜는 것은 논문 전체를 재현하는 것이 아니다. Cache Placement와 Admission은 기본 대조군이다. |
| [FluidPD v2](https://arxiv.org/html/2610.06917v2) | FluidToken은 D 여유에서 제한된 Prefill 작업을 처리한다. FluidRole은 Weight 재로드 없이 P/D 역할을 바꾼다. 논문은 Azure와 ShareGPT Trace를 사용한다. | D Borrowing을 실행하면 FluidToken 방식과 비교한다. [SGLang 역할 전환](https://github.com/sgl-project/sglang/pull/28403)은 v0.5.21에 포함되었다. 논문 전체 코드와 License는 확인하지 못했다. |
| [KAIROS v1](https://arxiv.org/html/2607.02043v1) | P Queue 및 예상 TTFT로 Whole-request Deflection을 정한다. D에서는 Decode SLO를 고려해 안전한 Chunk를 선택한다. 저자 평가는 DeepSeek-V2-Lite, 2P/2D A100, vLLM 0.18.1을 사용한다. | 단순 Idle-only Deflection은 KAIROS 재현이 아니다. [논문의 코드 링크](https://github.com/sudokara/Kairos)는 이번 감사에서 접근되지 않았다. 실행 또는 License는 미확인이다. |
| [IndexServe v1](https://arxiv.org/html/2611.41127v1) | D가 Index Query/Key/Weight Projection을 수행한다. 별도 장치가 Index를 저장하고 Scan과 Top-k Select를 수행한다. D가 sparse Attention에 결과를 사용한다. | 아래 별도 설명을 참조한다. 코드와 License는 확인하지 못했다. |
| [IndexCache v1](https://arxiv.org/html/2603.12201v1) | 원본 GLM-4.7-Flash에서 별도 DSA 30B 모델을 학습했다. H100 8개에서 SGLang DP8로 Prefill을 평가했다. | 해당 학습 Checkpoint의 공개 Weight를 확인하지 못했다. 원본 GLM-4.7-Flash는 그 Checkpoint가 아니다. 임의 Layer 간 Index 재사용은 Exact 대조군으로 쓸 수 없다. |
| [AttnEx v1, 2026-12-01](https://arxiv.org/html/2612.01233v1) | Head 수를 Layer별로 고르고 Score·Top-k 연산을 결합한다. 논문은 H100 단일 Layer 측정과 H200 8개 TTFT를 구분한다. | Streaming Top-k는 이미 연구했다. 축소된 Head에서 정확한 Top-k를 구해도 원본 Indexer 선택과 동일하다는 뜻은 아니다. H100 Online PD 증거가 아니다. |
| [HybridCache, NeurIPS 2026](https://www.microsoft.com/en-us/research/publication/hybridcache-enhancing-prefix-caching-for-linear-softmax-language-models/) | Recurrent Head의 변화가 작은 State를 재사용한다. 행·열 두 축으로 State를 양자화한다. | Exact BF16 Control과 다른 계약이다. State 단위 불일치 및 Head별 저장은 이미 연구되었다. 공개 코드와 License는 확인하지 못했다. |
| [PrefixChain v1](https://arxiv.org/html/2611.40264v1) | Anchor State와 저랭크 Residual을 저장한다. GPU가 Residual을 복구한다. | 논문의 품질 결과는 원본 State와 Bitwise 동일함을 뜻하지 않는다. Exact 조건에서 이 압축을 적용하지 않는다. 코드와 License는 확인하지 못했다. |
| [FrontierReplay v1](https://arxiv.org/abs/2611.26020) 및 [HiState v1](https://arxiv.org/abs/2610.41508) | FrontierReplay는 Forward를 자르지 않고 구조적 경계의 State를 정확히 재생성한다. HiState는 KV와 Recurrent State에 다른 저장 Tier를 사용한다. | Exact 경계 Checkpoint, State-only Replay 또는 State Tiering만으로는 새 기여라고 할 수 없다. |
| [PPD Disaggregation v2, ICML 2026](https://arxiv.org/html/2603.13358v2) | 첫 Prompt와 Multi-turn Append Prefill을 구분한다. 기존 KV가 있는 D에서 Suffix Prefill을 수행할 수 있다. | D-local Suffix 재사용은 이미 알려졌다. [SGLang PPD RFC](https://github.com/sgl-project/sglang/issues/45416)와 [구현 PR](https://github.com/sgl-project/sglang/pull/45423)을 별도 확인한다. 논문 Artifact와 License는 미확인이다. |
| [NVIDIA Dynamo Conditional Disaggregation](https://docs.dynamo.nvidia.com/dynamo/v1.5.0/advanced-customizations/conditional-disaggregation) | D의 Cache Overlap을 뺀 실질 입력 길이와 Load를 고려한다. [Dynamo 코드](https://github.com/ai-dynamo/dynamo)와 [NIXL 코드](https://github.com/ai-dynamo/nixl)를 공개했다. | Cache-aware Routing을 대조군으로 둔다. 저장소별 License/NOTICE와 모델 License를 별도로 적용한다. |

IndexServe의 §4.1은 Projection과 Scan/Select 경계를 정의한다. §5의 평가 서버는 Ascend 910C NPU 16개를 탑재한 Ascend A3다. 모델은 DeepSeek-V3.2 INT8과 GLM-5.1 INT4다. 논문은 KV와 Index를 미리 불러온 뒤 Generation을 시작한다. 평가한 개선은 **Decode 범위**다. 이를 H100의 Native Sparse Prefill TTFT로 인용하지 않는다. 반대로 논문의 Decode 범위가 Prefill에서 동일한 분리의 신규성을 자동으로 보장하지도 않는다. 이 감사에서 IndexScan/Select와 Attention을 분리한 H100 Prefill 경로는 실행하지 않았다. [IndexServe §4–5 및 Appendix](https://arxiv.org/html/2611.41127v1).

현재 Native Hybrid APC를 먼저 시험한다. [vLLM Issue #62862](https://github.com/vllm-project/vllm/issues/62862)는 Standalone NIXL과 MultiConnector 조합의 Reuse 차이를 보고한다. 이는 외부 Issue Report다. 동일 증상을 로컬에서 검증하지 않고 구조적 한계로 부르지 않는다. 동일 Context·Precision에서 커널만 변경할 때는 실제 Dispatch를 확인한다. vLLM이 Mixed Backend PD를 거부한다면 P/D 모두 동일 Backend를 사용하는 합법적 Toggle을 우선한다.

## 재사용한 내부 근거

| 고정 보고서 | 이번 PoC에 적용하는 결론 |
|---|---|
| [PD–SD Composability, f8c174b](https://github.com/jyssys/MLLM-EP/blob/f8c174bdfc639cb97557fbfba002e61164667e6f/poc_flashvep/reports/pd_sd_composability_final_summary.md) | H200의 16K/128, 1.85 QPS에서 Decode는 가속됐고 E2E p95는 11.8% 악화됐다. P 처리 용량 변화가 있어 이 값을 H100에 이식하지 않는다. SD는 이번 실험에서 제외한다. |
| [Speculation-aware Architecture, 56edc2c](https://github.com/jyssys/MLLM-EP/blob/56edc2cda617b338d1a2e5544d6c97ceab886c12/poc_flashvep/reports/speculation_aware_elastic_final_summary.md) 및 [Pure-prefill 분석](https://github.com/jyssys/MLLM-EP/blob/56edc2cda617b338d1a2e5544d6c97ceab886c12/poc_flashvep/reports/sd_pure_prefill_opportunity.md) | H200 16K/128의 Agg E2E p95는 6.344→2.450 s로 감소했다. PD에서는 4.085→4.546 s로 증가했다. 동일한 Decode 가속이 Producer Queue를 없애지 않았다. |
| [CP Composition Successor, 236e16c](https://github.com/jyssys/MLLM-EP/blob/236e16c1ab2a3b4d81540a0d073780b16885b393/poc_flashvep/reports/cp_composition_successor_poc.md) | H100의 PCP regime별 최저 지연은 Best Static 대비 15.42% 빨랐다. 단순 Concurrency 규칙이 같은 Oracle 이득을 전부 회수했다. Cross-DCP 정합성이 실패했고, PCP+DCP 결합은 Warm-up에서 차단됐다. 별도 P/D와 실제 Collective/Handoff 조합을 검사해야 한다. |
| [FluidToken-style vs Loop Split, a4c9e4a](https://github.com/jyssys/MLLM-EP/blob/a4c9e4a69386b0cd9b50d8b3e5be3af05aa0b751/poc_flashvep/reports/looped_pd_fluidtoken_vs_dynamic_loop_split_final_summary.md) | Token Warm-up 실패로 네 방식 비교가 `BLOCKED_CORRECTNESS`였다. Loop N8 검사 통과는 FluidToken 대비 성능 우위가 아니다. |
| [D-local Prefill, 3b3633d](https://github.com/jyssys/MLLM-EP/blob/3b3633dbc64bcd916c2ba1ff513deb4226cc647d/poc_flashvep/reports/ouro_huginn_loop_aware_d_local_prefill_cross_phase_batching_final_summary.md) | N32 Whole/Chunked/Paced 정합성은 통과했다. 두 모델의 Loop 추가 이득은 검증하지 못했다. Probe 완료는 Online Decode-safe Window를 입증하지 않는다. |
| [KV Admission Recovery, 2d683cc](https://github.com/jyssys/MLLM-EP/blob/2d683cce8ebc926c9d410944b705cbcb6f6031a0/poc_flashvep/reports/looped_pd_kv_admission_profiling_adaptive_prefill_headroom_final_summary.md) | Ouro의 적격 N128 Profile에서 P Kernel Union은 66.582%, P Completion Rate는 Reference 대비 78.800%였다. Huginn N24는 D KV Credit Refusal이 중앙 43 시점 중 28회였다. P Queue를 Compute 포화만으로 설명하지 않는다. |

Notion 아카이브는 이 감사의 공개 URL 조회에서 접근하지 못했다. 위 GitHub 고정 Revision을 근거로 사용했다. 논문의 수치나 외부 이슈를 이번 H100의 Online 결과와 합산하지 않았다.
