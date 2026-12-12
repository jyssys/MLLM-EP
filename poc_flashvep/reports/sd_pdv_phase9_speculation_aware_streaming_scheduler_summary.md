# SD-PDV Phase IX — Streaming scheduler and deployment selection

## 핵심 결과

**Track A — Prefill 개입 효과 확인.** Graph 2PV/1D에서 전체 토큰 상한을 8,192로 유지하고 Prefill cap만 4,096으로 제한했다. 3GPU LongBench 지속 부하에서 SLO 통과가 712/1,280건에서 1,196/1,280건으로 늘었다. 독립 반복은 1,200/1,280건이었다. 이 개입은 P/DV 대비 평균 E2E 격차를 줄이지 못했다. 고부하에서 원격 D/V가 차지하는 시간은 별도로 식별하지 못했다.

**Track B — `NO_INCREMENTAL_SD_SCHEDULER_BENEFIT`.** SASS는 실제 실행에서 generation 요청 순서와 Prefill admission을 바꿨다. 그러나 3GPU Native Agg 지속 실행에서 SASS와 S5는 모두 1,280/1,280건을 통과했다. 두 goodput은 약 6.21 req/s였다. 2GPU 혼합 지속 부하에서 SASS는 S5보다 한 건 더 통과했지만 E2E p95는 높았다. 평가한 범위에서 강한 S5 대비 실질적인 추가 이득을 확인하지 못했다.

**Track C — 공동 선택의 추가 이득 미확인.** 배치와 정책을 함께 고른 D6는 실행 전에 이전 M1과 동일한 Agg DP3, global 8,192를 선택했다. 실제 goodput은 6.050 req/s였다. 같은 GPU의 측정 후보 15개에서 Oracle 대비 regret은 2.58%였다. 이 결과는 3GPU의 한 봉인된 배치 선택에 한정한다.

## 범위

이 실험은 실제 vLLM 배치 결정을 바꾼다. 가설은 두 가지다. 첫째, Prefill admission이 반복 D/V 경계와 별개로 스트리밍 간격을 바꿀 수 있다. 둘째, 이전 speculative round의 진행량을 사용하면 강한 일반 deadline 정책보다 나은 결정을 내릴 수 있다. 두 가설은 독립적으로 검증한다.

Phase VI `5daa0ab386`, Phase VII `586880a9aaf7`, Phase VIII `d6052a519e`의 실행 경로를 사용했다. Phase VII에서 M1과 M2는 20/21개 조건에서 같은 배치를 골랐다. 유일한 차이가 난 조건에서 M2의 goodput은 M1보다 9.76% 낮았다. 이번에는 배치 예측 입력만 바꾸지 않는다.

Phase VIII의 2GPU DFlash K15 held-out 실측에서 초기 KV는 평균 63.123 ms였다. 반복 D/V 경계는 491.894 ms였다. 비율은 7.793×였다. 문서 bootstrap 95% CI는 [7.316, 8.287]였다. 식별한 원격 작업은 평균 92.555 ms였다. 이는 양수 generation 격차 합의 13.25%였다. 반복 경계 전체를 추가 통신으로 분류하지 않는다.

모델은 Qwen3-8B, DFlash, EAGLE3의 이전 checkpoint로 고정했다. Runtime은 vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1 및 BF16이다. Chunked Prefill과 CUDA Graph를 유지했다. Core 비교는 APC OFF다. 아래 일반 서빙과 Batch-invariant 정합성 검증은 다른 결과다.

개발과 held-out을 나눴다. 기본 SLO는 TTFT 5 s, TPOT 33 ms/token, 요청별 positive burst-gap p95 150 ms, 그리고 완료 기한 `5 s + 최대 출력 토큰 × 33 ms`다. 정상 완료와 joint attainment 90%가 필요하다. 실패와 미완료도 분모에 둔다. Goodput의 분모는 첫 예정 도착부터 마지막 완료까지다.

새 Scheduler의 이득을 주장하려면 S1/S2, S4 및 S5와 비교한다. TTFT p95 또는 E2E p95가 5% 넘게 늘거나 토큰 처리량이 5% 넘게 줄면 별도 절충으로 표시한다. 전체 SLO 개선만으로 이 절충을 숨기지 않는다. TPOT와 burst gap도 각각 평가한다. 이는 held-out 실행 전의 판정 기준이다.

## Track A — Prefill admission과 관측 경계

설치된 Native `long_prefill_token_threshold`는 요청 하나의 chunk를 제한한다. 같은 iteration의 전체 Prefill 예산과 같지 않다. 새 훅은 Native KV 할당 전에 실제 prompt 위치만 별도로 제한한다. 이 실험에서는 CUDA Graph의 정적 최대 토큰 예산을 유지할 수 있다.

다음은 DFlash K15, Graph 2PV/1D, GPU 3–5의 개발 대조다. QPS는 6.4다. 요청 128건의 입력과 도착 trace를 맞췄다. 첫 네 행은 같은 가벼운 host observer를 사용했다. 마지막 두 행도 같은 scheduler observer를 사용했다. 짧은 대조 결과를 지속 가능한 서비스 용량으로 해석하지 않는다.

| 정책, global 8,192 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Native | 66/128 | 2.795 | 780.613 | 26.473 | 234.543 | 5,709.558 |
| Prefill cap 4,096 | 121/128 | 5.122 | 748.062 | 27.878 | 149.012 | 5,645.111 |
| Prefill cap 2,048 | 122/128 | 5.118 | 827.626 | 31.471 | 87.198 | 5,370.087 |
| S4 deadline | 112/128 | 4.708 | 981.411 | 25.549 | 179.990 | 6,113.735 |
| S5 aggregate | 128/128 | 5.360 | 1,790.603 | 20.784 | 82.167 | 6,612.570 |
| S6 SASS | 128/128 | 5.347 | 1,714.498 | 21.646 | 80.376 | 6,823.359 |

독립 Prefill cap만으로 짧은 Graph PV/D 대조의 burst gap과 SLO가 바뀌었다. 2,048 cap의 TPOT p95는 기본보다 높았다. 이는 스트리밍 간격과 평균적인 토큰 진행이 다른 지표임을 재확인한다. 이 개입이 D/V 전환 시간을 줄였는지는 위 표로 판단하지 않는다.

Prefill cap 2,048을 유지하면서 계획된 generation 위치 상한을 128로 제한한 별도 실행에서 TPOT p95는 45.745 ms/token이었다. Burst-gap p95는 387.734 ms였다. 두 지표 모두 Verify cap 없이 실행한 대조보다 높았다. 이 대조는 계약상 새 요청이나 토큰을 삭제하지 않는다. 어떤 iteration에 generation을 넣을지를 바꾼다. 이 결과를 모든 Verify cap이나 다른 부하에 일반화하지 않는다.

Target CUDA 이벤트는 통신 및 요청별 GPU kernel time과 별도다. GPU 3–4에서 샘플을 수집했다. 두 이벤트가 모두 완료된 뒤 elapsed time을 읽었다. GPU 전체를 동기화하지 않았다. 샘플의 mixed iteration 35개에서 CUDA stream span의 중앙값은 63.261 ms였다. Generation-only 33개에서는 11.806 ms였다. 같은 두 그룹에서 관측한 request별 최대 엔진 commit gap의 iteration 중앙값은 77.165 및 20.301 ms였다. 두 집단의 작업량을 통제한 kernel replay가 아니다.

Graph PV/D Prefill cap 2,048의 무계측/표본/무계측에서 각 arm은 256/256건을 완료했다. SLO 통과는 각각 242, 243, 241건이었다. 절대값 기준 최대 observer 변화는 3.86%였다. 최대 Clean drift는 2.23%였다. 시간 기준은 통과했다. 그러나 첫 Clean과 전체 출력 토큰이 같은 쌍은 표본 실행 174/256건, 둘째 Clean 168/256건이었다. 따라서 일반 모드의 CUDA 표본은 진단 자료다. 완전한 요청별 물리 비용 분해도 아니다.

다른 Batch-invariant 대조는 QPS 4.8에서 수행했다. 같은 Prefill cap을 사용했다. 무계측 기준과 표본·둘째 무계측의 전 출력은 각각 256/256건이 일치했다. 최대 observer 변화는 2.20%였다. 최대 Clean drift는 3.80%였다. 두 시간 관문을 모두 통과했다. CUDA stream span 중앙값은 mixed 37개에서 86.719 ms, generation-only 26개에서 20.717 ms였다. 두 집단의 배치 작업량은 다르다. 이 표본은 특정 CUDA 실행 구간의 적격 측정이다. 요청별 TTFT/E2E closure 또는 D/V 물리 전환 비용을 제공하지 않는다.

초기 P/V 엄격 분리 대조는 일시 중단했다. 대기 prompt가 실행 슬롯을 얻을 수 없는데 prompt-only 차례를 강제했다. 이 판단은 generation과 Prefill을 모두 막았다. 실제 스케줄러 접점의 재현 테스트가 수정 전 실패했다. 수정 후 슬롯이 찼을 때 generation을 계속 허용했다. 같은 부하의 재실행에서 128/128건이 완료됐다. SLO는 44/128건이 통과했다. TPOT p95는 184.398 ms/token이었다. 엄격 분리 자체는 이 개발 조건에서 성능 개선이 아니다.

### 새 원문에서의 지속 Prefill 개입

아래 실행은 GPU 3–5에서 같은 DFlash K15, LongBench 원문, QPS 6.4 및 N1,280 예정 도착 trace를 사용했다. 모두 1,280건을 완료했다. 각 행은 첫 독립 시작이다. 표본 계측을 붙이지 않았다.

| 배치 및 예산 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Native Agg DP3, global 8,192 | 1,244/1,280 | 6.036 | 457.343 | 10.671 | 113.354 | 2,534.670 |
| Native 2P/1DV, global 8,192 | 1,280/1,280 | 6.195 | 816.235 | 10.545 | 81.742 | 3,050.289 |
| Graph 2PV/1D, global 8,192 | 712/1,280 | 3.434 | 802.799 | 29.219 | 232.433 | 6,318.305 |
| Graph 2PV/1D, global 4,096 | 1,231/1,280 | 5.939 | 775.216 | 29.824 | 135.564 | 6,206.119 |
| Graph 2PV/1D, global 8,192, Prefill cap 4,096 | 1,196/1,280 | 5.761 | 788.087 | 31.903 | 146.586 | 6,654.798 |

Graph PV/D의 전체 상한만 줄였을 때 토큰 처리량은 1,497.979에서 1,493.324 tok/s로 변했다. 독립 Prefill cap의 처리량은 1,493.801 tok/s였다. 두 개입 모두 스트리밍 SLO 통과를 크게 늘렸다. 전체 상한을 줄이는 효과를 전부 Prefill 때문이라고 볼 수는 없다. 독립 Prefill cap은 그 효과 중 일부를 재현했다. 두 개입 모두 Native 2P/1DV의 E2E와 TPOT에는 도달하지 못했다.

같은 1,280건과 원문 60개를 짝지었다. 개입 전 Graph PV/D의 평균 E2E는 P/DV보다 1,304.586 ms 길었다. 전체 상한 4,096은 이 격차를 61.844 ms 줄였다. 원문 단위 95% CI는 [38.598, 85.153] ms였다. 관측한 격차의 4.74%였다. Prefill만 제한하면 E2E 격차는 147.965 ms 증가했다. 증가량의 95% CI는 [122.355, 174.215] ms였다. 평균 generation 격차도 132.997 ms 증가했다. 세 실행에서 전 출력이 같은 부분집합에서도 효과 방향은 같았다. 전체 상한 대조는 605쌍이었다. Prefill-only 대조는 593쌍이었다. 이 수치는 배치 처리 개입이 바꾼 사용자 지연이다. 통신이나 순수 P/V 간섭의 기여율이 아니다.

같은 방식으로 Graph의 첫 S5와 SASS 실행을 비교했다. 무개입 Graph 대비 P/DV와의 평균 E2E 격차는 각각 404.350 및 278.551 ms 커졌다. 증가량의 원문 단위 95% CI는 각각 [348.923, 459.972] 및 [225.352, 330.148] ms였다. SASS는 S5보다 짧은 E2E를 보였다. 그러나 두 정책 모두 정적 개입보다 전체 응답 격차를 줄인 것은 아니다.

## Track B — 실제 스케줄러와 정합성

SASS는 두 동작을 제어한다. Running generation의 순서를 정한다. 같은 iteration에 들어갈 Prefill 위치의 수를 정한다. K, 이전 수락 prefix, 이전 확정 진행량은 다음 commit의 slack 계산에 반영한다. 사용자에게 아직 방출하지 않은 token을 미래 정보로 읽지 않는다. Engine commit과 client emission은 분리한다.

S4는 지난 commit과 deadline을 쓴다. S5는 이전 배치에서 관측한 총 dispatch-to-result 비용을 추가한다. S6는 K와 진행량을 사용한다. 세 정책은 같은 admission 및 aging 제어를 사용한다. User-visible emission을 버퍼링하지 않는다. 샘플러, KV ownership, EOS, rejection 경로는 Native에 남긴다. [구현과 제어점](../sd_pdv_phase9/scheduler_design.md)을 참조한다.

Aging은 오래 기다린 Prefill과 generation을 보호한다. KV 용량이나 실행 슬롯이 없으면 Native 제약이 우선한다. 표에 포함한 주요 SASS 지속 실행은 모든 요청을 완료했다. 이는 임의 부하에서 starvation이 없다는 보장이 아니다. Fairness 보호를 제거한 SASS는 검증하지 않았다.

DFlash K15, 3GPU Agg, QPS 6.4 개발 trace에서 SASS는 표본 iteration 270개 중 14개에서 실제 running 순서를 바꿨다. 이 수는 선택한 요청 집합의 변화와 같지 않다. 같은 SASS 상태에서 S5 cap을 별도로 계산한 그림자 대조에서는 15/270개의 cap이 달랐다. 3/270개에서는 실제 실행한 Prefill 위치 수가 그 S5 cap보다 컸다. 이는 같은 입력 상태에 대한 정책 비교다. 다른 정책으로 실제 실행한 결과가 아니다. Native 2P/1DV의 cap 차이는 1/97개였다. Prefill cap을 2,048로 맞춘 Graph 2PV/1D에서는 9/96개였다. 그중 4개에서 실제 실행한 Prefill 위치 수가 S5 cap을 넘었다. 초기 Graph 설정의 S5 그림자 값은 수집하지 않았다.

동일 Agg 개발 대조에서 SASS 정책 계산의 표본 중앙값은 78.65 µs였다. S5는 73.12 µs였다. SASS의 표본에는 270개, S5의 표본에는 271개의 nonempty iteration이 있었다. 계산 시간에는 상태 읽기, 우선순위 계획 및 admission 선택이 들어간다. 전체 serving CPU 또는 사용자 latency에 대한 overhead로 해석하지 않는다.

2GPU, 1K 입력과 1,024 고정 출력의 Batch-invariant 검증에서 DFlash K15와 EAGLE3 K5는 Agg 및 P/DV 각각 48/48건이 같은 TP1 Target AR와 전 토큰 일치했다. DFlash의 Natural EOS에서는 Agg, P/DV, Graph PV/D가 각각 48/48건 일치했다. EAGLE3의 Natural EOS는 Agg와 P/DV가 각각 48/48건 일치했다. 이 검증은 stochastic exactness를 의미하지 않는다.

DFlash의 세 배치에서 취소도 검증했다. 각 배치에서 한 스트림을 일곱 토큰에서 닫았다. 나머지 일곱 요청은 완료했다. 취소한 동일 입력을 다시 보냈을 때 128/128 출력 토큰이 Target AR와 일치했다. 취소 검증의 완료율은 일반 서빙 순위에 포함하지 않는다.

GPU 0–2의 첫 지속 실행에서 SASS는 1,280/1,280건을 충족했다. 개발에서 고른 Agg 정적 Prefill cap은 1,277/1,280건을 충족했다. Goodput은 각각 6.210 및 6.196 req/s였다. SASS의 burst-gap p95는 67.971 ms였다. 정적 cap은 106.939 ms였다. SASS의 TTFT p95는 499.783 ms, E2E p95는 2,544.935 ms였다. 정적 cap에서는 각각 478.758 ms와 2,497.137 ms였다. 이 첫 대조에서는 고정 예산 대비 burst gap이 감소했다. Goodput 차이는 약 0.24%였다. 한 시작의 결과만으로 S5 대비 SD-specific 이득을 판정하지 않는다.

별도로 봉인한 정적 global 2,048도 같은 GPU에서 실행했다. 1,278/1,280건이 통과했다. Goodput은 6.200 req/s였다. Burst-gap p95는 66.686 ms로 SASS와 비슷했다. E2E p95는 2,476.600 ms였다. 따라서 67.971 ms의 SASS 결과는 정적 Prefill cap 대비 개선이지만, 정적 global 상한을 충분히 튜닝했을 때도 유지되는 개선은 아니다.

같은 Native Agg의 S5와 SASS는 각각 1,280/1,280건을 통과했다. Goodput은 각각 6.210516 및 6.210471 req/s였다. S5와 SASS의 burst-gap p95는 각각 69.457 및 67.971 ms였다. E2E p95는 각각 2,531.935 및 2,544.935 ms였다. 이 시작에서는 추가 speculative progress 정보가 실질적인 goodput 개선을 보이지 않았다.

동일 GPU의 별도 확인은 정책별 서버 시작 세 번으로 수행했다. 각 시작에서 128건의 같은 도착 trace를 재생했다. 명목 QPS는 6.4다. 실제 도착 구간은 19.494초였다. 정적 대조는 global 상한 8,192와 독립 Prefill cap 4,096을 사용했다. 아래 지연은 각 시작의 p95 세 값 중 중앙값이다. Goodput의 대괄호는 최솟값과 최댓값이다.

| 정책 | 시작별 SLO 통과 (각 128건) | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Prefill cap 4,096 | 128 / 127 / 127 | 6.143 [6.137, 6.194] | 503.464 | 13.913 | 109.494 | 2,677.287 |
| S5 | 128 / 127 / 128 | 6.182 [6.132, 6.183] | 494.960 | 12.828 | 73.062 | 2,568.140 |
| SASS | 128 / 127 / 128 | 6.165 [6.132, 6.184] | 502.852 | 12.670 | 71.295 | 2,571.394 |

S5와 SASS는 세 번 모두 통과 건수가 같았다. 두 정책의 goodput 범위는 겹쳤다. SASS의 E2E p95 중앙값은 S5보다 3.255 ms 높았다. 이 반복은 짧은 trace의 서버 간 변동을 보여준다. 별도 N1,280 지속 실행의 결과를 대체하지 않는다.

같은 GPU 0–2에서 Native 2P/1DV도 비교했다. Prefill producer는 그대로 유지했다. 새 정책은 DV worker에 적용했다.

| 정책, 2P/1DV | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1,280/1,280 | 6.203 | 812.491 | 10.727 | 81.230 | 3,101.649 |
| S2 | 1,280/1,280 | 6.203 | 825.506 | 10.483 | 82.431 | 3,071.523 |
| S3 | 1,279/1,280 | 6.199 | 804.526 | 10.709 | 81.357 | 3,032.785 |
| S4 | 1,279/1,280 | 6.198 | 842.080 | 10.502 | 83.270 | 3,098.141 |
| S5 | 1,279/1,280 | 6.198 | 826.477 | 10.495 | 82.239 | 3,085.559 |
| SASS | 1,280/1,280 | 6.201 | 832.519 | 10.509 | 83.460 | 3,043.200 |

2P/1DV의 SASS는 Native보다 낮은 E2E를 보였다. 그러나 S3의 E2E가 더 낮았다. 모든 정책의 goodput 차이는 0.1% 미만이다. 이 조건에서도 SASS만의 개선을 확인하지 못했다.

같은 GPU에서 Prefill TP1과 DV TP2를 쓴 Native 대조도 실행했다. 1,272/1,280건이 통과했다. Goodput은 6.071 req/s였다. 같은 3GPU 예산에서 TPOT p95는 5.564 ms/token으로 낮았다. TTFT p95는 4,470.493 ms였고 E2E p95는 5,304.185 ms였다. 이 조건에서는 낮은 TPOT가 낮은 전체 지연으로 이어지지 않았다.

Graph PV/D에는 S5와 SASS를 같은 제어 설정으로 적용했다. 첫 지속 실행에서 두 정책의 SLO 통과는 1,278/1,280 및 1,280/1,280건이었다. Goodput은 각각 6.135와 6.145 req/s였다. SASS의 TTFT p95는 S5 대비 1,935.513에서 1,656.924 ms로 낮았고, E2E p95는 6,988.651에서 6,713.427 ms로 낮았다. TPOT p95는 23.018에서 23.411 ms/token으로 높았다. 같은 GPU의 정적 global 4,096과 비교하면 SASS의 TTFT와 E2E는 모두 높았다. 첫 S5 대비 절충을 정적 기준선이나 Native P/DV 대비 이득으로 해석하지 않는다.

독립 지속 반복에서는 S5와 SASS가 모두 1,280/1,280건을 통과했다. Goodput은 각각 6.144와 6.142 req/s였다. TTFT p95는 1,853.158에서 1,650.395 ms로 낮았다. E2E p95는 6,700.772에서 6,728.963 ms로 높았다. TPOT p95는 22.956에서 23.933 ms/token으로 높았다. Graph에서 S5 대비 낮은 TTFT는 두 번 관측했다. 같은 비교의 E2E 개선은 재현되지 않았다. Graph의 독립 Prefill cap 역시 둘째 실행에서 1,200/1,280건을 통과했다. 첫 실행은 1,196/1,280건이었다.

### 요청 진행량과 예산 제어의 분리

같은 Graph 배치와 설정으로 held-out 128건을 실행했다. 각 행은 단일 시작이다. `No progress`는 예상 진행량만 제거한다. 이 대조에도 Verify 위치 수 기반 비용은 남는다. `S5`는 이 두 SD-specific 입력을 모두 사용하지 않는다.

| 정책 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| S5 | 128/128 | 5.765 | 1,980.537 | 23.469 | 77.440 | 6,420.848 |
| SASS | 128/128 | 5.807 | 1,788.615 | 22.319 | 77.418 | 6,105.833 |
| No progress | 128/128 | 5.757 | 1,746.819 | 23.680 | 79.308 | 6,163.641 |
| No acceptance | 128/128 | 5.774 | 1,808.453 | 24.213 | 80.624 | 6,480.059 |
| No adaptive budget | 64/128 | 2.974 | 869.230 | 36.068 | 240.199 | 6,198.971 |
| No priority | 128/128 | 5.740 | 1,759.363 | 24.622 | 78.538 | 6,310.694 |
| Adaptive global only | 128/128 | 5.794 | 1,825.975 | 23.049 | 75.713 | 6,309.737 |

`No adaptive budget`은 SASS의 우선순위를 유지한다. 대신 Prefill cap을 8,192에 고정한다. 이 대조의 저하는 충분히 튜닝한 정적 예산에도 적용되는 결과가 아니다. 다른 제거 대조에서는 지연값은 달라졌다. 통과 건수는 달라지지 않았다. Readiness를 분리하는 비동기 원격 Scheduler, 동적 K, fairness 제거 대조는 평가하지 않았다.

### 2GPU에서의 알고리즘 대조

GPU 6–7의 Agg DP2, 8K/512, QPS 1.6 결과다. 측정 문서는 21개다. 독립된 warm-up 문서는 12개다. 두 알고리즘과 네 정책에서 각각 128/128건이 SLO를 충족했다. 모두 단일 시작이다.

| 알고리즘 | 정책 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| DFlash K15 | Tuned static | 1.696 | 302.876 | 4.519 | 57.222 | 2,590.699 |
| DFlash K15 | S4 | 1.704 | 293.965 | 4.675 | 29.875 | 2,669.141 |
| DFlash K15 | S5 | 1.705 | 322.959 | 4.263 | 62.382 | 2,457.152 |
| DFlash K15 | SASS | 1.697 | 313.093 | 4.278 | 61.456 | 2,468.404 |
| EAGLE3 K5 | Tuned static | 1.687 | 297.438 | 6.677 | 33.036 | 3,713.731 |
| EAGLE3 K5 | S4 | 1.683 | 302.686 | 6.809 | 32.141 | 3,768.767 |
| EAGLE3 K5 | S5 | 1.681 | 334.481 | 6.563 | 60.250 | 3,655.643 |
| EAGLE3 K5 | SASS | 1.681 | 314.748 | 6.591 | 60.927 | 3,665.585 |

두 알고리즘에서 SASS의 TTFT는 S5보다 낮았다. 그러나 TPOT와 E2E의 우위는 없었다. 정적 또는 S4 대조의 burst gap이 더 낮은 경우도 있었다. 이 부하에서 SD-specific goodput 이득을 확인하지 못했다.

### 4GPU 단기 대조

DFlash K15, GPU 4–7, LongBench, 예정 QPS 8.0이다. 같은 N128 trace를 사용했다. 각 행은 별도 서버 시작이다. 여섯 구성 모두 128건을 완료했다. 앞선 4GPU Batch-invariant 대조에서 Agg의 S5와 SASS, 그리고 2P/2DV의 SASS는 각각 48/48건이 같은 TP1 Target AR와 전 토큰 일치했다.

| 배치 및 정책 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Agg DP4, Native global 8,192 | 124/128 | 8.160 | 443.964 | 12.892 | 131.010 | 2,423.400 |
| Agg DP4, S5 | 128/128 | 8.434 | 517.359 | 12.261 | 72.165 | 2,587.350 |
| Agg DP4, SASS | 128/128 | 8.403 | 509.881 | 14.697 | 75.937 | 2,716.794 |
| Agg TP2×DP2, Native global 8,192 | 128/128 | 8.474 | 350.795 | 12.587 | 128.030 | 2,390.419 |
| 2P/2DV, Native global 8,192 | 128/128 | 8.328 | 978.228 | 7.288 | 31.626 | 2,503.373 |
| 2P/2DV, SASS | 128/128 | 8.272 | 960.839 | 7.256 | 34.215 | 2,459.855 |

DP4에서 SASS와 S5의 통과 건수는 같았다. SASS의 TPOT와 E2E p95는 더 높았다. 2P/2DV의 SASS는 Native보다 낮은 E2E p95를 보였다. 그러나 goodput은 더 낮았다. 실행한 구성 중 Native TP2×DP2의 goodput이 가장 높았다. 이 결과는 단기 실행이다. 지속 처리 용량, 공동 선택의 순위 변화, 또는 TP2에서의 SASS 성능을 입증하지 않는다.

### Bursty 혼합 부하

DFlash K15, GPU 6–7, Agg DP2다. 1K/512와 16K/64 요청을 섞었다. Nominal QPS는 3.0이다. 개발 문서와 다른 held-out 문서에 128건을 보냈다. 모두 정상 완료했다.

| 정책 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Native global 8,192 | 91/128 | 2.026 | 1,338.418 | 29.889 | 284.914 | 3,395.971 |
| Tuned global 2,048 | 126/128 | 2.808 | 1,363.936 | 29.013 | 90.650 | 2,998.723 |
| Static Prefill cap | 125/128 | 2.782 | 1,378.936 | 30.053 | 106.455 | 3,085.858 |
| S4 | 98/128 | 2.179 | 1,438.687 | 29.763 | 250.779 | 2,926.961 |
| S5 | 128/128 | 2.851 | 1,462.027 | 23.804 | 91.898 | 2,950.266 |
| SASS | 128/128 | 2.847 | 1,470.456 | 23.495 | 87.766 | 2,747.107 |

SASS의 E2E p95는 S5보다 6.89% 낮았다. 그러나 goodput은 증가하지 않았다. 같은 요청 128건의 평균 E2E 차이는 −6.914 ms였다. 원문 단위 95% CI는 [−36.572, 21.610] ms였다. 정적 global 대조보다 TTFT p95가 7.81% 높았다. 이는 사전에 정한 TTFT 5% 기준을 넘었다. 이 개선은 단기 부하에서 관측한 절충이다. 같은 세 정책의 별도 지속 trace도 사전에 봉인했다.

별도 지속 trace에는 약 199.105초 동안 640건이 도착했다. 이 trace는 같은 held-out 문서를 사용했다. 도착 trace와 서버 시작은 달랐다. 세 정책은 모두 640건을 완료했다.

| 정책 | SLO 통과 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) | 출력 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned global 2,048 | 629/640 | 3.143 | 1,573.167 | 28.128 | 91.058 | 3,548.328 | 956.748 |
| S5 | 639/640 | 3.192 | 1,747.334 | 21.988 | 91.136 | 3,581.191 | 956.607 |
| SASS | 640/640 | 3.197 | 1,765.521 | 21.958 | 90.715 | 3,611.436 | 956.493 |

SASS의 goodput은 S5보다 0.14% 높았다. 통과 요청 한 건의 차이다. 두 정책의 TPOT는 비슷했다. SASS의 E2E p95는 S5보다 30.245 ms 높았다. 짧은 대조의 E2E p95 개선은 재현되지 않았다.

정적 global 2,048은 지속 부하에서도 90% 기준을 넘었다. S5와 SASS는 이 기준선보다 TPOT p95가 낮았다. SASS의 TTFT p95는 정적 대조보다 12.2% 높았다. 세 정책의 토큰 처리량은 비슷했다. 지속 결과에서도 goodput과 TTFT를 함께 개선한 증거는 없었다.

### SLO 기준을 바꾼 사후 분석

같은 3GPU Agg 지속 실행에 TTFT 1 s와 TPOT 33 ms/token을 적용했다. Burst-gap 한도가 100 ms일 때 S5는 1,280/1,280건, SASS는 1,279/1,280건, 정적 global 2,048은 1,278/1,280건을 통과했다. 한도를 50 ms로 낮추면 각각 956, 942, 920건이었다. 이때 기본 global 8,192는 1,145/1,280건을 통과했다. 네 배치 모두 90%에 미달했다. E2E deadline은 그대로 두었다. 이 값은 고정 실행을 재채점한 결과다. 새 SLO로 Scheduler를 실행한 성능이 아니다.

## Track C — 사전 배치 선택

원래 Phase VII M1의 학습 cohort 1,113개에서 계수를 재현했다. 초기 후보 bank는 학습 프롬프트와 해시 20개가 겹쳤다. 이 bank는 실행하지 않았다. Fitting에 쓰인 실제 원자료에서 원문 ID와 해시를 제외했다. 새 지속 LongBench bank에는 측정 원문 60개를 넣었다. 재검사에서 원래 M1과의 프롬프트 해시 교집합은 0개였다.

새 입력에서 동결 M1은 Agg를 예측 선택했다. M1이 예측한 Agg 및 2P/1DV goodput은 각각 5.898 및 6.038 req/s였다. 차이는 M1의 5% tie-break 범위 안에 있었다. M1은 낮은 예측 TTFT를 선택 기준으로 사용했다. 이 값은 입력 기반 예측이며 실제 held-out 성능이 아니다.

새 선택기는 같은 Native 배치의 개발 대조로 M1의 추정을 보정한다. 정적 8,192-token 기준선과 다른 정책의 차이를 사용한다. 적격 후보의 차이가 5% 안이면 예측 TTFT가 낮은 후보를 고른다. Graph PV/D, Verify cap 실험 및 observer 대조는 이 보정에 들어가지 않는다. 원래 집계에서는 Native 후보가 아닌 PV/D 대조가 같은 키를 사용할 때 fitting이 중단됐다. 회귀 테스트로 다시 만들었다. 후보 집합을 먼저 제한하도록 수정했다. 이 수정은 serving 정책이나 측정값을 변경하지 않았다.

새 LongBench trace는 1,280건을 205.665초 동안 도착시키도록 고정했다. Warm-up 12건과 평가 원문 60개의 문서는 분리했다. 개발 cohort 22개를 사용한 공동 선택기는 M1과 같은 Agg DP3, Native 8,192를 선택했다. 이 배치의 예측 attainment는 95.83%였다. 예측 goodput은 5.898 req/s였다. SASS로 제한하면 Agg DP3를 골랐다. 이 경우 예측 attainment는 97.40%, goodput은 5.994 req/s였다. 두 예측 goodput은 5% 이내다. 공동 선택에서 사용한 예측 TTFT p95는 Native 790.228 ms와 SASS 816.565 ms였다. 이 선택은 첫 최종 서버를 실행하기 전에 봉인했다.

| 봉인된 선택 | 실제 실행할 구성 |
|---|---|
| 이전 M1 및 공동 선택 D6 | Agg DP3, Native global 8,192 |
| D5 일반 스케줄러 | Agg DP3, S4 |
| M1 배치를 고정한 SASS | Agg DP3, S6 |
| P/DV만 허용한 튜닝 | 2P/1DV, Native global 4,096 |

같은 구성을 고른 정책은 같은 실제 실행을 공유한다. 이를 독립 두 실행으로 세지 않는다.

| 결정 | 실제 SLO 통과 | 실제 Goodput (req/s) | 측정 Oracle 대비 regret |
|---|---:|---:|---:|
| M1 및 D6 공동 선택 | 1,247/1,280 | 6.050 | 2.58% |
| D5 일반 스케줄러 | 1,260/1,280 | 6.113 | 1.56% |
| M1 배치를 고정한 SASS | 1,280/1,280 | 6.210 | 0.001% 미만 |
| P/DV만 허용한 튜닝 | 1,278/1,280 | 6.187 | 0.38% |
| 개발에서 고른 정적 대조 | 1,277/1,280 | 6.196 | 0.24% |

Oracle은 같은 GPU 0–2에서 실행한 15개 지속 구성으로 제한했다. 최고 goodput은 S5의 6.211 req/s였다. SASS는 기존 배치를 그대로 사용해 기본 정책보다 높은 goodput을 기록했다. S5도 같은 수준이었다. D6는 M1과 같은 배치와 같은 정책을 선택했다. 따라서 D6에만 적용되는 배치 선택 개선은 없었다.

예측을 낸 21개 구성 중 14개에서 실측값과 짝을 지었다. 예측 적격 13개는 모두 실측 적격이었다. 실측 적격 14개 중 13개를 예측했다. SLO attainment의 절대 오차 평균은 2.15%p였다. Goodput의 절대 오차 평균은 0.212 req/s였다. TTFT, TPOT, E2E의 p95 절대 오차 평균은 각각 1,194.234 ms, 5.277 ms/token, 3,752.988 ms였다. 적격성 예측이 이 조건에서 작동했지만, 절대 tail latency는 정확하지 않았다. 이 배치 선택 실험은 3GPU의 한 지속 부하에 한정한다.

## 관련 연구

[Reservoir](https://arxiv.org/abs/2612.10091)는 cumulative deadline slack을 chunked Prefill에 사용한다. [VelServe](https://arxiv.org/abs/2611.18392)는 관측한 iteration tail을 이용해 mixed batch의 Prefill 일을 조절한다. Deadline이나 Prefill cap 자체는 신규 기여로 보지 않는다. [ForeSpark](https://arxiv.org/abs/2611.13442)는 Draft 및 Verify 예산을 공동으로 배분한다. Phase IX의 SASS는 K를 고정하고 discrete admission과 request order를 비교한다. 신규 기여 판정에는 강한 S4 및 S5 대비 실제 추가 이득이 필요하다.

## 해석과 적용 범위

**Track A.** 독립 Prefill 상한은 Graph PV/D의 스트리밍 SLO를 바꿨다. 이 결과는 전체 token budget을 줄인 효과와 구분된다. 그러나 TTFT, TPOT, E2E는 서로 다른 지표다. 해당 개입은 평균 E2E 격차를 닫지 못했다. 고부하 D/V 경계의 새 물리 분해는 확보하지 못했다. CUDA stream 표본과 Phase VIII의 D/V 측정은 다른 증거다.

**Track B.** SASS를 실제 Native Scheduler에 연결했다. 진행량을 사용한 정책이 일부 iteration의 예산을 바꿨다. 그러나 이 동작 차이가 곧 SD-specific 성능 이득은 아니다. Graph에서 S5보다 낮은 TTFT는 반복됐다. 정적 대조보다 낮은 TTFT는 아니었다. Bursty 대조에서는 짧은 E2E 개선이 지속 실행에서 사라졌다. Native 지속 대조에서 S5 또는 튜닝 정적 기준선 대비 실질적인 goodput 개선을 확인하지 못했다.

**Track C.** 같은 배치에서 Scheduler를 바꾸면 일부 측정값이 달라졌다. 그러나 봉인한 공동 선택은 M1과 같은 배치와 정책을 골랐다. 이 실행에서는 추가 배치 선택 이득이 없다. P/DV-only 기준선보다 goodput도 높지 않았다. 이 결과를 다른 모델이나 모든 부하에 일반화하지 않는다.

**미계측 범위.** 모든 후보에 대해 고부하의 완전한 물리 구간을 계측하지 않았다. 새로운 비동기 remote readiness, 동적 K, 확률 샘플링의 동일성은 검증하지 않았다. 고정 K 정책의 실행을 비교했지만 K의 독립 효과를 모든 조건에서 분리하지 않았다. 5/6/8GPU 확장과 mixed placement도 실행하지 않았다. Phase V–VIII의 정합성 HOLD가 적용되는 후보를 근거 없이 포함하지 않았다.

현재 근거로 SASS나 공동 선택을 논문의 핵심 성능 기여로 승격하지 않는다. Prefill admission의 독립 개입은 유효한 Motivation 결과다. 후속 정책은 튜닝한 정적 예산과 S5를 기준으로 삼아야 한다. 추가 진행량 정보가 S5와 다른 실행을 만드는 조건과 그 조건의 느린 꼬리를 먼저 검증하는 것이 적절하다.

## 재현과 보존

작업 브랜치는 `flashvep/sd-pdv-phase9-streaming-scheduler`다. 원자료는 `/home/esjung/external/sd-pdv-phase9-20261213`에 있다. 프롬프트 본문과 출력 토큰 배열은 원자료에만 남겼다. Git에는 요청별 계측, 수치표, 실행 명령, 봉인 및 SHA-256 검증 자료를 보존했다.

- [실행 순서와 계측 정의](../sd_pdv_phase9/README.md), [스케줄러 설계](../sd_pdv_phase9/scheduler_design.md)
- [영문 그림과 CSV 탐색](../sd_pdv_phase9/artifacts/figures/index.html), [온라인 서빙 CSV](../sd_pdv_phase9/artifacts/online_serving.csv)
- [명령과 실패 기록](../sd_pdv_phase9/artifacts/invocations.csv), [원자료 SHA-256 목록](../sd_pdv_phase9/artifacts/raw_sha256.tsv)
- [주 실행 봉인](../sd_pdv_phase9/artifacts/selection_lock.json), [보조 실행 봉인](../sd_pdv_phase9/artifacts/secondary_selection_lock.json), [실제 실행 검증](../sd_pdv_phase9/artifacts/locked_execution.json)

고정 vLLM 환경의 단위 및 접점 테스트 12개가 통과했다. 이 검증은 위의 실제 serving 또는 GPU 정합성 검증과 별도다.

봉인한 held-out 실행 65개에서 입력 해시, 도착 시각, 정책 및 소스 해시를 확인했다. 이 실행들은 예정 요청 39,808건을 모두 완료했다. 이 수는 구성과 반복에 따른 요청 합계다. 고유 원문 수가 아니다. 별도 정합성 및 취소 관문 32개가 등록된 계약을 통과했다.

GPU 예약은 27개였다. 26개는 정상 수집으로 종료했다. 한 예약의 초기 엄격 P/V 분리를 중단했다. 해당 명령과 재실행을 모두 남겼다. 실험 등록 구간은 21.870 GPU-hours였다. burner 복원까지 포함한 예약은 21.941 GPU-hours였다. 첫 GPU 예약 시작부터 마지막 실험 종료까지 약 2.942시간이 지났다. [GPU 예약 원장](../sd_pdv_phase9/artifacts/gpu_reservations.csv)에 시작과 종료를 기록했다.

원래 checkout, Phase VIII 및 TTS-PDV의 HEAD와 Git index 해시가 이전과 같았다. TTS-PDV의 `a80c1bba119`, `resume_batch.json` 및 정지한 프로세스 세 개를 보존했다. 승인된 burner를 GPU 0–7에서 확인했다. 각 GPU가 복원 검증을 시작한 뒤 새 토큰을 생성했다. [보존 확인](../sd_pdv_phase9/artifacts/preservation_receipt.json)과 [burner 확인](../sd_pdv_phase9/artifacts/burner_final.json)에 근거를 남겼다.
