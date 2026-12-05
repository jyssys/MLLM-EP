# Native 동시 실행과 Profiling

V의 위치만 변경해도 비용이 달라졌다. 같은 Native `(PV)(DV)(V)` 구성에서 D와 V를 함께 실행하면 최종 p95와 V HTTP p95가 증가했다. P에 V를 함께 두면 그 차이가 작았다. 이 관측은 같은 모델 상주와 같은 KV 예산에서 얻었다.

| V 요청의 목적지 | 첫 최종 p95 (s) | 두 번째 최종 p95 (s) | V HTTP p95 (ms) | Decode 통과 |
|---|---:|---:|---:|---:|
| GPU 5, 전용 V | 10.797 | 10.325 | 76.019, 76.751 | 25/32, 31/32 |
| GPU 4, D와 공유 | 13.470 | 13.585 | 130.241, 113.326 | 28/32, 23/32 |
| GPU 3, P와 공유 | 10.722 | 10.832 | 75.831, 77.893 | 32/32, 31/32 |

각 Arm은 Offered 1.5 req/s에서 같은 32개 문제를 사용했다. 두 실행은 같은 서버 시작에서 순서를 바꿨다. 독립 시작 2회로 취급하지 않는다. GPU 3은 NUMA 0이고 GPU 4–5는 NUMA 1이다. 이 표만으로 Compute, HBM, CUDA Context Switching, CPU Scheduler의 기여를 분리하지 않는다.

같은 NUMA 노드의 GPU 0–2를 쓴 첫 독립 재실행에서도 방향이 같았다. 전용 V와 D 공유 V의 최종 p95는 10.777초와 13.485초였다. V RPC p95는 각각 74.240 ms와 110.622 ms였다. Decode 통과는 25/32와 14/32였다. GPU 0–2의 모델 상주 및 KV 예산은 같았다.

같은 시작에서 D와 공유하는 V 제출을 최대 20 ms 동안 미루는 정책을 검사했다. 이 정책은 열려 있는 Native Generator Stream만 관측한다. 실제 Decode의 다음 실행 가능 시각이나 물리적 GPU Idle을 보지 않는다.

224개 V 호출 중 219개에서 시작 시 D 스트림이 열려 있었다. 219개 모두 제출 시에도 D 스트림이 열려 있었다. 실제 최대 Host 대기는 22.302 ms였다. 이 값은 Asyncio 실행 지연을 포함한다. 즉시 제출 대비 최종 p95는 13.485→13.975초였다. Decode 통과는 14/32→16/32였다. 이 대조는 95% 기준을 넘지 못했다.

P와 D의 GPU를 서로 바꾼 독립 시작에서는 다음 결과를 얻었다. GPU 0–2의 상주 구성은 같았다. 기본 V 경로만 바꾼 비교의 모델, KV 예산, 문제, Offered QPS는 같았다.

| V 경로 | 최종 p95 (초) | V RPC p95 (ms) | Decode 통과 |
|---|---:|---:|---:|
| 전용 V | 12.008 | 81.805 | 26/32 |
| D와 공유 | 13.690 | 122.819 | 17/32 |
| P와 공유 | 10.988 | 89.002 | 31/32 |
| D와 공유, 최대 20 ms 목표 대기 | 13.453 | 120.412 | 30/32 |

두 번째 대기 대조에서는 218개 호출이 D 스트림이 활성인 상태에서 대기를 시작했다. 같은 218개는 제출 시점에도 D 스트림이 열려 있었다. 최대 실제 대기는 21.963 ms였다. 첫 반복과 두 번째 반복의 Decode 개선 폭은 달랐다. 두 시작 모두 이 대기 정책의 절대 Decode 기준을 입증하지 못했다.

검증을 D와 공유할 때 최종 p95가 증가한 방향은 독립 시작 세 번에서 유지됐다. P와 공유한 V가 전용 V보다 항상 느리지는 않았다. 이 결과는 D의 간섭을 분리해야 할 동기다. 모든 경우에 전용 V GPU가 필요하다는 증거는 아니다.

## Scoring PRM의 실제 Kernel 구간

독립 V Worker에 실제 검색에서 나온 토큰 배열을 사용했다. 배치 조건은 Pooling API에 제출한 후보 수다. Native Engine의 물리 배치 크기와 같다고 가정하지 않는다.

| 입력 | 후보 수 | 평균 입력 tokens/후보 | Clean HTTP 중앙값 (ms) | Kernel 합집합 중앙값 (ms) | Profile의 HTTP 중앙값 변화 | Profile의 HTTP p95 변화 |
|---|---:|---:|---:|---:|---:|---:|
| Long | 8 | 577.95 | 121.73 | 92.24 | −4.04% | −3.73% |
| Long | 16 | 502.25 | 209.14 | 171.14 | +0.41% | +2.84% |
| Long | 32 | 512.48 | 422.11 | 352.48 | −0.18% | −0.15% |

나머지 9개 조건은 오버헤드 기준을 통과하지 못했다. 위 표는 격리한 V의 Microbenchmark다. Live Search 전체의 상시 Kernel Busy나 CPU 지연을 대체하지 않는다.

Nsight의 HBM 등 GPU Counter 조회는 8개 GPU에서 `Insufficient privilege`를 반환했다. 권한을 바꾸지 않았다. P의 Live Capture는 기준을 통과하지 못했다. Clean 평균 대비 TTFT p95 변화는 −72.59%, TPOT p95 변화는 −67.00%, 최종 p95 변화는 −5.07%였다. 따라서 이 Capture의 P Kernel 구간은 진단 자료다. 이를 사용해 고정 물리 수요 비중을 계산하지 않는다.

D 및 V의 첫 Live Capture도 오버헤드 기준을 통과하지 못했다. D의 TTFT p95, TPOT p95, TBT p99 변화는 각각 −83.21%, −74.00%, −18.81%였다. V의 변화는 각각 −87.48%, −33.89%, −9.00%였다. 첫 Clean 결과의 지연이 두 번째 Clean보다 특히 컸다. 이 차이를 Profiler에 의한 가속 또는 Profiler 비용으로 단정하지 않는다.

## Native Engine Counter

초기 0.65 req/s 완전 PDV Beam의 동일 측정 구간에서 역할별 Counter를 읽었다. 표의 시간은 Native sequence 기준 평균이다. 여러 Sequence가 동시에 존재할 수 있다. 그러므로 열을 더해 GPU 사용 시간이나 Critical Path를 계산하지 않는다.

| 역할 | Engine 반복 | 반복당 평균 토큰 | Queue 평균 (ms) | Prefill 평균 (ms) | Decode 평균 (ms) |
|---|---:|---:|---:|---:|---:|
| P | 334 | 99.97 | 0.035 | 37.420 | 0 |
| D | 7,990 | 6.70 | 10.282 | 18.077 | 273.150 |
| V | 365 | 363.68 | 0.031 | 27.408 | 0 |

반복당 토큰은 동시 요청의 개수가 아니다. D에도 평균 18.077 ms의 Native Prefill 경로가 기록됐다. D를 독립 GPU로 배치해도 이 Counter에 Prefill이 없다고 가정하면 안 된다. NIXL 대기, Sibling Branch 초기화, 실제 D Kernel의 비용은 이 Counter만으로 분리하지 않는다.

## P→D와 V에 전달한 데이터

같은 32건의 0.65 req/s 완전 PDV에서 NIXL 전송량은 7,285,506,048 bytes였다. Native Counter의 전송 시간 합은 2.297초였다. 전송들은 서로 겹칠 수 있다. 이 합을 요청의 Critical Path로 보지 않는다. P의 KV Descriptor를 JSON으로 표현한 합은 161,950 bytes였다.

Scoring V를 위해 생성한 요청의 JSON Payload 합은 740,480 bytes였다. Client 준비의 p95는 9.895 ms였다. 준비 시간에는 검증 입력의 Tokenization과 Client 처리가 들어간다. 이 코호트의 V 응답 크기는 측정하지 않았다. V가 Generator KV를 받은 것이 아니다.

4GPU ThinkPRM의 V 2개 Beam에서는 V 요청 Payload가 1,830,741 bytes였다. 두 단계 응답 Body는 합계 2,240,379 bytes였다. Client 준비 p95는 14.417 ms였다. 헤더 또는 실제 링크의 Wire Bytes는 아니다. ThinkPRM의 Critique도 응답 크기에 포함된다.

완전 PDV의 여러 후보에서 첫 Stream은 NIXL Descriptor를 사용한다. 나머지 Sibling Stream은 첫 Stream이 시작된 뒤 D에 제출된다. 동일 입력과 후보 수는 유지된다. 집계의 Native `n>1`과는 제출 구조가 다르다. 따라서 이 Native 실행에서 관측한 집계와 완전 분리의 차이를 물리적 P/D 위치만의 효과라고 해석하지 않는다.

## D-local Append 대조

캡처를 종료한 뒤 같은 Native P/D/V 서버에서 별도로 실행했다. Offered QPS 0.65와 문제 32개를 고정했다. 기본 동작은 P 호출 384회였다. D-local 경로는 그중 196회에서 P를 거치지 않았다. 보수적으로 활성 Sequence 한도를 4로 둔 이전 고부하 검사는 이 경로가 한 번도 선택되지 않았다.

활성 Sequence 한도 16을 사용한 대조에서 최종 p95는 10,663.32→9,706.34 ms였다. Decode 통과는 31/32→30/32였다. 이 설정은 95%의 절대 Decode 기준을 충족하지 못했다. 이 실험은 기존 PPD의 핵심 아이디어에 대한 Native 대조다. 원본 PPD의 전체 정책을 재현하지 않는다.

## Runtime과 메모리 경계

H100 8대는 각각 81,559 MiB를 보고했다. GPU 간 Topology는 NV18이었다. GPU 0–3은 NUMA 0이고 GPU 4–7은 NUMA 1이었다. Native vLLM 0.32.0+cu129, Torch 2.13.0+cu129, NIXL 1.4.1, Driver 570.211.01을 사용했다.

| 체크포인트 | Weight bytes | Weight GiB |
|---|---:|---:|
| Qwen3-8B | 16,381,470,720 | 15.256 |
| Qwen2.5-Math-PRM-7B | 15,256,944,644 | 14.209 |
| Skywork Reward V2 Qwen3-8B | 15,136,819,200 | 14.097 |
| ThinkPRM-14B | 29,540,067,328 | 27.511 |
| Llemma-MetaMath-7B | 13,477,093,376 | 12.552 |
| Llemma Reward | 67,487,940,608 | 62.853 |
| Qwen3-30B-A3B | 61,064,245,248 | 56.871 |

이 Weight 값은 Safetensors Index의 메타데이터다. CUDA Graph, Workspace, KV를 포함하지 않는다. 34B V의 독립 실행은 68,047 MiB를 관측했다. Llemma 생성기와 이 V의 Weight 합만 75.405 GiB다. 동일 GPU에서 실험의 고정 KV 예산을 더하면 81,559 MiB 한도를 넘는다. 이것은 설정에 대한 메모리 계산이다. 실제 Colocation OOM을 측정한 결과가 아니다.

## 고정한 모델 Revision

| 모델 | Hugging Face Snapshot |
|---|---|
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| `Qwen/Qwen2.5-Math-PRM-7B` | `0610740060112df12585d00a1c5f4624d2f59051` |
| `Skywork/Skywork-Reward-V2-Qwen3-8B` | `6f19fdefb933293d4898bdb59a96f7223d998659` |
| `launch/ThinkPRM-14B` | `1d1b415037cccf826fab6cc1b02c1dac199c0c0f` |
| `tkitsers/Llemma-metamath-7b` | `c9db76324e6bfb74b5fdd3d893b58a57b8f18074` |
| `tkitsers/Llemma-reward-model` | `abea61651ca252a4ad3afbd8ad7fb1b7a12fd057` |
| `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |

Qwen3-30B-A3B는 전용 생성기 GPU에서 시작했다. 준비 시 실제 생성 Worker 메모리는 68,074 MiB였다. V Worker는 23,784 MiB였다. 각 Worker에 8 GiB의 KV 예산을 사용했다. 8B 배치의 생성기 KV 예산 18 GiB와 다르다.
## 예열 후 계측 재검사

별도 문제 16개로 전체 Native 경로를 예열했다. P와 V를 다른 시작에서 계측했다. P 계측의 TTFT p95는 두 Clean 평균 대비 −10.21%였다. V 계측의 TTFT p95는 −13.55%, TBT p99는 −6.31%였다. 두 Capture 모두 5% 기준을 통과하지 못했다. 관측된 Kernel Busy를 적격 물리 수요로 사용하지 않는다.

D Graph 계측에서 토큰 진행이 멈췄다. P는 일부 NIXL Block의 Lease 만료를 보고했다. 비계측 Preflight와 첫 Clean은 완료했다. 소유를 확인한 계측 Client만 중단했다.

Native Eager로 바꾼 후속 대조에서도 D를 계측한 요청 32건이 모두 Timeout이었다. 첫 비계측 Arm은 32건을 완료했다. CUDA Graph 없이도 계측 문제가 발생했다. 따라서 Graph를 실패의 필요조건으로 볼 수 없다. 계측이 없는 NIXL이 이 원인으로 멈춘다는 증거는 아니다. 엔진과 Client 계측을 계속 사용했지만, 전체 P/D/V의 물리적 수요 비율은 미측정으로 남긴다.

원자료: `prof_warm_p/`, `prof_warm_d/`, `prof_warm_v/`, `prof_eager_d/`.

## NIXL 없는 독립 생성기 계측

동일 Qwen3-8B를 네이티브 집계 모드로 실행했다. 기존 128문제의 실제 생성 Prompt를 사용했다. Cold Prefill은 첫 토큰을 포함한다. Hot-prefix Decode는 129-token 입력에서 128-token Prefix를 유지한다. 입력의 남은 토큰과 출력 32개를 실제 계산한다. Live Search와 NIXL 전송은 포함하지 않는다.

첫 P 대조는 Cache Salt를 배치마다 변경했다. 그래도 Native Prefix 적중률은 세 구성에서 모두 52.92%였다. 배치 내 재사용을 제거하지 못했다. 따라서 Cold Prefill 구간의 물리 근거로 채택하지 않았다.

D 대조의 Prefix 적중률은 세 구성에서 모두 99.22%였다. 배치 16에서 24개 Prompt 배치를 계측했다. Kernel 구간 합집합의 중앙값은 231.748 ms였다. 두 Clean 평균 대비 Profile의 HTTP 변화는 p50 +2.31%, p95 +3.05%였다. 두 Clean의 변화는 각각 −2.11%, −0.55%였다. 이 조건만 오버헤드와 Cache 기준을 충족했다. 배치 4는 Profile의 HTTP p95가 +6.55%여서 진단으로 남겼다.

P 재실험에서는 Native APC를 명시적으로 껐다. Prefix 적중은 0이었다. 평균 703.74-token 입력의 배치 16에서 Kernel 구간 합집합의 중앙값은 257.834 ms였다. HTTP Profile 변화는 p50 +0.92%, p95 +3.38%였다. 두 Clean 사이의 변화는 +1.83%, −0.12%였다. 이 조건만 Cold 기준, Observer Overhead와 Clean Drift 기준을 모두 통과했다. 짧은 입력과 긴 입력의 배치 4는 어느 한 오버헤드 또는 Drift 기준을 넘었다.

원자료: `prof_gen_isolate_p/`, `prof_gen_isolate_p_noapc/`, `prof_gen_isolate_d/`. [적격 독립 Kernel 구간](../pdv_feedback_aware_placement/evidence/figures/26_isolated_generator_physical.png). 같은 규모의 실제 검색에서 P/D/V가 처리하는 Batch Shape의 분포를 확보한 것은 아니다. 이 구간을 Live Search의 물리 수요 비율이나 Decode SLO로 사용하지 않는다.

## Decode Gap 시작 시점의 V 동시 실행

D에 검증을 보낸 두 독립 시작에서 양의 Token Gap의 시작 시점을 검사했다. 첫 시작에서는 같은 GPU의 V RPC가 이미 열려 있었던 Gap 10,180개 중 18개가 34 ms를 넘었다. 나머지 17,420개 중에서는 7개가 초과했다. 물리 GPU를 교환한 시작에서는 각각 15/9,485와 14/18,464였다.

Gap이 길기 때문에 더 많은 V 구간과 우연히 겹치는 경우를 줄이려 Gap 시작 시점으로 분류했다. 이 값은 Client RPC의 동시 실행 관측이다. 검색 라운드와 부하가 다를 수 있다. 특정 GPU Kernel이 Gap의 직접 원인이라고 단정하지 않는다.

## Token Gap과 샘플러 JIT

MATH-500의 같은 128문제와 Offered 2.5 req/s를 사용했다. 3GPU Hybrid와 완전 PDV에서 별도 준비 요청 2개 및 16개를 검사했다. Hybrid는 2개를 먼저 실행했다. 완전 PDV는 16개를 먼저 실행했다. 각 Arm은 새 서버에서 시작했다. 두 준비 개수는 Triton의 Batch Shape, 실행 이력 및 Cache 상태를 동시에 바꿀 수 있다.

| 배치 | 준비 요청 | 완료 요청에서 1초 초과 Gap | 같은 GPU의 JIT 경고와 겹친 Gap | 측정 중 경고 | Decode 통과 |
|---|---:|---:|---:|---:|---:|
| `(PD)(PD)(V)` | 2 | 43 | 43/43 | 28 | 71/128 |
| `(PD)(PD)(V)` | 16 | 0 | — | 0 | 108/128 |
| `(P)(D)(V)` | 2 | 45 | 45/45 | 12 | 95/128 |
| `(P)(D)(V)` | 16 | 0 | — | 0 | 116/128 |

측정 중 경고는 `_topp_sb_stats_kernel`, `_topp_sb_step_kernel`, `_topp_sb_mask_kernel`에서 발생했다. 시간 해상도는 1초다. 로그와 같은 Worker의 Token Gap 구간이 겹쳤는지 확인했다. 하나의 경고가 여러 스트림에 해당할 수 있다. 경고 수와 Gap 수를 독립 표본으로 취급하지 않는다.

Native 설정의 JIT 준비는 켜져 있었다. 그런데 준비 요청 2개로는 측정에 필요한 조합이 모두 준비되지 않았다. 현재 샘플러는 요청별 RNG를 받으면 FlashInfer 경로에서도 Native 샘플러로 돌아간다. 이 조건에서 FlashInfer 설정만 바꾸는 것은 Triton 대조가 아니다. Seed 제거도 대조로 쓰지 않았다.

준비 요청을 늘린 두 대조에서 측정 중 경고와 1초 초과 Gap이 모두 없어졌다. 짧은 Gap에 의한 Decode 실패는 남았다. 상세 로그의 Observer Overhead를 검증하지 않았으므로 이 비교는 `DIAGNOSTIC`이다. 모든 Gap의 원인, Scheduler 개선, SLO 달성의 증거로는 쓰지 않는다.

원자료: `prof_jit_hybrid/`, `prof_jit_full/`, 표 `jit_audit.json`. [Gap과 경고 시점](../pdv_feedback_aware_placement/evidence/figures/23_jit_and_client_gap_diagnostic.png).

## 생성형 V의 KV Admission

ThinkPRM의 혼합 Beam·Best-of-2 대조에서 V 한 대의 Native 선점 Counter는 274회였다. V의 완료 Sequence Counter는 286개였다. 요청당 선점 비율 또는 고유 피해 요청 수를 이 두 값으로 계산하지 않는다. Native V Sequence의 Queue 평균은 7,996.01 ms였다. Queue p95는 공개 Histogram에서 20–30초 구간이었다.

동시 대조의 V 두 대에서는 선점이 총 3회였다. V의 완료 Sequence Counter는 288개였다. 평균 Queue는 6.09 ms였다. 두 배치의 V당 KV는 각각 8 GiB였고 최대 Sequence 설정은 64였다. 실행 중 한 로그에서 V 한 대는 16개 실행, 38개 대기, KV 95.9%를 기록했다. 설정한 최대 Sequence 수에 도달해서만 대기했다고 설명할 수 없다.

ThinkPRM의 체크포인트는 48개 Layer, KV Head 8개, Head Dimension 128을 사용한다. BF16의 K와 V를 합치면 토큰당 196,608 bytes다. 8 GiB를 128-token 블록으로 내림하면 43,648 tokens다. Native 시작 로그도 43,648 tokens를 보고했다. 모든 요청이 8,192 tokens를 점유하는 경우의 로그상 최대 동시성은 5.33이었다. 실제 요청 길이, Cache 공유, 배치 효율과는 별개의 용량 계산이다.

위의 V 두 대 Arm에는 우선순위 정책도 켜져 있었다. 생성기 복제 수와 전체 V KV 용량도 달랐다. 이 시작 비교만으로 KV 용량, 복제 수, 우선순위의 효과를 분리하지 않는다. Native 선점은 CUDA Kernel을 즉시 중단한다는 뜻이 아니다.

### 같은 배치에서 8→16 GiB만 변경

Qwen3-8B 세 대와 ThinkPRM-14B 한 대를 유지했다. 순서를 교환한 두 GPU 집합에서 같은 MATH-500 32문제와 0.75 req/s의 도착 Trace를 사용했다. Beam과 Best-of-2는 각각 16문제다. Native Priority Scheduler를 양쪽에 사용했고 모든 제출은 우선순위 0이었다. 최대 Sequence 64와 Context 8,192 tokens를 유지했다.

| GPU 집합 | V의 KV (GiB) | Native 선점 | V Sequence 평균 Queue (ms) | Prefix 적중 tokens / 조회 tokens | 최종 p95 (초) | Decode | 정답 |
|---|---:|---:|---:|---|---:|---:|---:|
| 0–3 | 8 | 322 | 7,615.340 | 121,088 / 398,070 | 202.876 | 30/32 | 20/32 |
| 0–3 | 16 | 0 | 0.374 | 293,632 / 394,756 | 173.228 | 31/32 | 18/32 |
| 4–7 | 8 | 254 | 6,910.187 | 142,848 / 400,942 | 217.623 | 31/32 | 19/32 |
| 4–7 | 16 | 0 | 0.210 | 300,288 / 417,643 | 173.757 | 30/32 | 19/32 |

모든 Arm은 32/32건을 완료했다. 시작 로그에서 KV 용량은 43,648→87,296 tokens였다. 16 GiB는 두 시작에서 선점을 없앴다. Prefix 적중과 대기 시간도 함께 변했다. 단계 간 간섭을 GPU Compute 경합만으로 설명할 수 없다. 모델 실행 수가 같으므로 검증기를 추가할 필요 없이 개선할 수 있는 조건이 관측됐다.

16 GiB 대 8 GiB의 최종 p95 비율은 0.825 [95% CI 0.798, 0.854]였다. Verified Goodput은 2.753배 [2.667, 2.831]였다. 평균 TPOT p95 비율은 0.999, TBT p99 비율은 0.976이었다. 두 독립 시작의 Paired 값이다. 품질 차이는 −3.13%p [−7.81, 0.00]%p였다. 어느 KV 구성도 두 시작을 모두 Decode에서 통과하지 못했다. 정합성·품질·반복 Gate를 통과한 배치 개선은 아니다.

[KV 용량, 선점, 대기와 최종 지연](../pdv_feedback_aware_placement/evidence/figures/25_generative_verifier_kv.png). 원자료는 `think_memory4_{left,right}/`와 `paired_think_kv.json`에 있다.

### 단독 Native ThinkPRM의 Prefill 및 Decode

두 H100에서 ThinkPRM-14B를 단독으로 실행했다. 순서를 교환했고 APC를 껐다. 같은 실제 검색 Trace에서 가져온 8개 대응 입력을 각 셀에 사용했다. Critique는 125–1,281 tokens를 입력으로 받고 1,024 tokens를 고정 생성했다. Verdict는 2,152–4,358 tokens를 입력으로 받고 한 토큰을 생성했다. 본 계측에서 Prefix 적중과 Native 선점은 없었다.

| 요청 종류 | 제출 폭 | Client TTFT p50, GPU 6 · 7 (ms) | Native Prefill 평균 (ms) | Native Decode 평균 (초) |
|---|---:|---|---|---|
| Critique | 1 | 76.206 · 76.205 | 60.822 · 53.890 | 12.012 · 12.063 |
| Critique | 4 | 100.237 · 85.461 | 57.369 · 43.316 | 12.203 · 12.306 |
| Verdict | 1 | 202.902 · 178.273 | 169.557 · 162.824 | 0 · 0 |
| Verdict | 4 | 505.419 · 524.387 | 368.918 · 368.506 | 0 · 0 |

Client의 Critique 첫 토큰 이후 시간 중앙값은 12.000–12.306초였다. Native Phase 시간은 Sequence별 벽시계 시간이다. 제출 폭 4에서 실제 Kernel이 같은 Batch에 모두 포함됐다고 보지 않는다. Verdict의 Decode가 0으로 집계된 것은 출력이 한 토큰이라 후속 Decode가 없었기 때문이다. 이 결과는 `MEASURED_MICROBENCHMARK`다. Live 배치의 물리 GPU 비용 또는 재생성 품질을 대신하지 않는다.

[두 검증 Forward의 단독 계측](../pdv_feedback_aware_placement/evidence/figures/30_thinkprm_isolated_phase_probe.png). 원자료는 `prof_think_phase_{left,right}/isolated_v/phase_cost.json.gz`다.

### Batch Invariance의 단독 생성 비용

같은 Native Qwen3-8B를 단독 GPU에서 실행했다. 두 물리 GPU에서 모드 순서를 교환했다. 같은 16개 실제 Prompt와 Seed를 사용했다. 64개 출력 토큰을 고정했다. APC를 껐고 NIXL과 검증 모델을 사용하지 않았다. 아래는 `MEASURED_MICROBENCHMARK`다.

| 제출 폭 | GPU 6의 기본→Invariance TPOT p50 (ms) | GPU 7의 기본→Invariance TPOT p50 (ms) |
|---:|---|---|
| 1 | 6.919→21.408 | 6.913→21.319 |
| 4 | 7.011→20.886 | 7.022→20.300 |
| 16 | 7.309→20.586 | 7.321→20.489 |

동일 GPU에서 Invariance의 토큰당 중앙 지연은 2.80–3.09배였다. 이 변화에는 NIXL이나 V가 필요하지 않았다. 런타임 모드의 실행 경로가 달랐지만, 어느 Kernel이 비용을 지배하는지는 계측하지 않았다. 기본의 양의 Gap p99는 7.310–12.390 ms였다. Invariance는 21.213–23.335 ms였다. Invariance 폭 16만 두 GPU에서 각각 1/1,008개 Gap이 34 ms를 넘었다. 따라서 단독 모드 비용과 Live Search의 긴 Tail을 구분한다.

[단독 생성기의 ON/OFF 대조](../pdv_feedback_aware_placement/evidence/figures/32_native_batch_invariance_single_gpu_cost.png). 원자료는 `prof_bi_probe_{left,right}/`다.
