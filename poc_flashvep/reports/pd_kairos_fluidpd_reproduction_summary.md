# KAIROS 및 FluidPD Native vLLM 부분 재현

두 계열의 실행을 H100에서 실제로 측정했다. **공식 구현의 재현으로 간주하지 않는다.** 실행한 방법은 같은 Native vLLM, Native HTTP, 원본 BF16과 실제 NIXL을 사용한 Proxy다.

## 원본과 재현 범위

[KAIROS 원문](https://arxiv.org/html/2607.02043v1)은 vLLM 0.18.1을 사용한다. P 대기 예측과 D Step 지연 예측을 모두 사용한다. 요청 전체를 D로 보낼지 결정하고, 요청의 Prefill Chunk 일정을 생성한다. [논문에 연결된 저장소](https://github.com/sudokara/Kairos)는 공개 clone과 GitHub API 조회가 모두 404를 반환했다. 현재 설치에 원본을 이식하지 못했다.

KAIROS-style Proxy는 P의 실제 in-flight 작업과 도착한 작업으로 예상 대기를 계산한다. 이미 계산한 요청 Prefix를 옮기는 대신 D에서 요청 전체를 Prefill 및 Decode한다. D의 Native Chunk 한도와 실측 Step 지연을 사용했다. 원문의 혼합 배치 회귀 모델과 요청별 Chunk 일정 전체는 구현하지 않았다.

[FluidPD v2](https://arxiv.org/html/2610.06917v2)는 SGLang 0.5.4와 NIXL을 사용한다. FluidToken은 P의 Prefix를 보낸 뒤 D가 Suffix를 이어서 계산한다. FluidRole은 각 역할에 적어도 한 Worker를 남긴다. 따라서 1P/1D에서는 원문 조건 아래 Role Switch를 실행할 수 없다. 코드 링크를 확인하고 별도로 검색했으나 저자의 실행 가능한 공개 구현을 찾지 못했다.

FluidToken-style Proxy는 P 압력이 높고 D 여유가 있다고 판단할 때 Prefix만 P에서 실행한다. D는 Native NIXL로 실제 Prefix를 가져와 Suffix를 계산한다. Suffix를 한 번에 한 요청에만 허용하는 Fenced 대조도 실행했다. FluidPD의 전체 압력 모델 또는 여러 D Worker의 동작을 재현한 결과가 아니다.

## Online Screening — 실제 요청 완료

아래는 Qwen3-8B, BF16, 16,384/16, 64건이다. GPU 2–3의 D 64-token 구성이다. P cap 4와 D 동기 스케줄링을 모든 Arm에 유지했다. 공식 논문 수치와 섞지 않았다. 이 설정은 정합성 확인을 완료하지 못했으므로 진단 성능이다.

| Offered req/s | 실행 | D 이동 요청 | TTFT p95 (ms) | TBT p99 (ms) | Decode 통과 | Joint Goodput (req/s) |
|---:|---|---:|---:|---:|---:|---:|
| 1.5524 | 공통 Native | 0 | 2,216.34 | 12.02 | 64/64 | 1.532 |
| 1.5524 | KAIROS-style | 1 | 1,910.61 | 12.04 | 63/64 | 1.509 |
| 1.5524 | Fenced FluidToken | 17 | 2,184.19 | 11.87 | 64/64 | 1.534 |
| 4.6572 | 공통 Native | 0 | 17,617.81 | 12.04 | 64/64 | 0.465 |
| 4.6572 | KAIROS-style | 4 | 15,597.02 | 15.41 | 59/64 | 0.562 |
| 4.6572 | Fenced FluidToken | 1 | 17,636.30 | 12.16 | 64/64 | 0.465 |
| 7.1649 | 공통 Native | 0 | 22,101.70 | 11.98 | 64/64 | 0.372 |
| 7.1649 | KAIROS-style | 3 | 20,636.32 | 12.04 | 64/64 | 0.488 |
| 7.1649 | Fenced FluidToken | 1 | 22,203.33 | 12.07 | 64/64 | 0.371 |

q=4.6572의 KAIROS-style은 TTFT가 낮았으나 절대 Decode 기준을 통과하지 않았다. q=7.1649의 Goodput 점추정이 개선됐다. 동일 구성의 자연 출력 정합성은 완료하지 못했으므로 최종 성능 이득으로 승격하지 않았다.

## 정합성 대조

처음 P→D Suffix 실험의 Fixed16 출력은 7/8건이 일치했다. D의 Late-FFN 기능을 켠 뒤의 자연 출력에서는 0/8건이 일치했다. 기존 P/D의 정확한 결과라고 취급하지 않았다.

FFN 기능을 끈 다른 Native 대조에서 P/D를 같은 128-token Chunk로 설정했다. 그 경우 8/8건이 일치했다. 같은 장치에서 P를 일반 정책으로 돌리고 D만 일반 정책으로 실행해도 8/8건이 일치했다. 동일 장치에서 P는 일반 정책, D는 128-token 제한인 경우도 8/8건이 일치했다. 따라서 처음의 실패를 Chunk 크기만으로 설명할 수 없다.

64-token D Proxy 구성의 별도 자연 출력에서 Whole deflection은 2/8, Fenced Suffix는 6/8건이 일치했다. 이 설정은 `HOLD_CORRECTNESS`다. 원래 Token 순서나 Position을 바꾸어 통과시키지 않았다.

## FFN 기능 OFF, 비동기 D 후속 대조

GPU 6–7과 Native 비동기 D에서 자연 출력 Whole deflection과 Fenced Suffix가 각각 8/8건 일치했다. 이 비교는 처음의 정합성 실패 설정과 다르다.

동일 구성의 4.6572 req/s, 64건에서 KAIROS-style은 7건을 실제 이전했다. TTFT p95는 17,320.31→13,953.74ms였다. 반면 TPOT p95는 5.67→11.04ms, TBT p99는 7.95→21.24ms였다. 64/64건의 절대 Decode SLO를 통과했지만, 상대 보호 기준은 통과하지 않았다. Fenced FluidToken은 1건을 실제 이전했다. TTFT p95는 17,385.10ms, TBT p99는 8.06ms였다. 기준선 대비 재현 가능한 우위는 입증되지 않았다.

Whole-deflection을 Foreground가 도착할 때 멈추는 별도의 대조를 시도했다. D-only 진단에서 둘 이상의 보조 요청이 한 Step에 들어와, 하나만 허용하는 Scheduler 검사에서 의도적으로 실패했다. 이 실행은 `FAILED_EXECUTION`이다. 실패한 실행을 성능 값으로 채우지 않았다.

같은 FFN 최적화를 적용한 공식 KAIROS/FluidPD의 우위는 검증하지 못했다. 확인한 비교 범위는 분리된 온라인 Proxy이다.

## 수정 Patch에서 동일 Late9를 적용한 Proxy

CUDA Graph Buffer를 수정한 뒤 64-token D 청크를 다시 검증했다. Held192에서 선택한 자연 출력 8건에 대해 강제 Whole deflection과 강제 Suffix를 각각 검사했다. Full 정책에서 둘 다 8/8건이 일치했다. BM25 Late9 정책에서도 같은 정책의 P-only와 각각 8/8건이 일치했다. 강제 경로는 정합성만 검증한다.

다음은 계측을 끈 별도 서버 시작 1회다. GPU 4–5, Qwen3-8B BF16, 16,384/16, 4.009 req/s 및 같은 Trace 128건을 사용했다. D 64-token 청크, P cap 4와 Native 비동기 정책을 맞췄다.

| 실행 | 실제 D 이전 | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Joint req/s | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|
| 공통 Native | 0/128 | 31,059.81 | 5.677 | 8.203 | 0.234 | 128/128 |
| KAIROS-style | 0/128 | 30,991.90 | 6.779 | 7.986 | 0.234 | 128/128 |
| Fenced FluidToken-style | 1/128 | 31,352.81 | 6.296 | 8.320 | 0.232 | 128/128 |
| Late9 P-only | 0/128 | 27,028.74 | 6.568 | 8.130 | 0.283 | 128/128 |
| KAIROS-style + 동일 Late9 | 0/128 | 27,024.15 | 5.758 | 8.198 | 0.283 | 128/128 |
| Fenced FluidToken-style + 동일 Late9 | 1/128 | 27,205.02 | 6.472 | 8.093 | 0.283 | 128/128 |

KAIROS-style의 보수적인 안전 조건을 충족한 요청은 0건이었다. 별도 보정에서 D Step 범위 p99는 15.21ms였다. 비동기 두 Step과 Decode 기준 및 3ms 여유를 합하면 34ms를 초과했다. 이 설정에서 KAIROS-style 결과의 차이를 요청 이전 효과로 보지 않는다. FluidToken-style은 Late9 적용 여부와 관계없이 1건만 옮겼다. Proxy의 동작을 확인한 결과다. 강한 공식 구현과의 최종 우위를 검증한 결과는 아니다.

[수정 후 N8 정합성](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_proxy64_gate) · [64-token 무계측 Fixed16](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_proxy64_online)

[128-token Proxy](../pd_native_salience_ffn_idle_parallelism/evidence/bidi_quantum128) · [64-token Proxy의 3개 QPS](../pd_native_salience_ffn_idle_parallelism/evidence/proxy_quantum64) · [동일 Geometry 정합성](../pd_native_salience_ffn_idle_parallelism/evidence/suffix_matched_donor)
