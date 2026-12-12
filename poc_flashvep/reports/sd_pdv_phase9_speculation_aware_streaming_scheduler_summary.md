# SD-PDV Phase IX — Streaming scheduler and deployment selection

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

## Track B — 실제 스케줄러와 정합성

SASS는 두 동작을 제어한다. Running generation의 순서를 정한다. 같은 iteration에 들어갈 Prefill 위치의 수를 정한다. K, 이전 수락 prefix, 이전 확정 진행량은 다음 commit의 slack 계산에 반영한다. 사용자에게 아직 방출하지 않은 token을 미래 정보로 읽지 않는다. Engine commit과 client emission은 분리한다.

S4는 지난 commit과 deadline을 쓴다. S5는 이전 배치에서 관측한 총 dispatch-to-result 비용을 추가한다. S6는 K와 진행량을 사용한다. 세 정책은 같은 admission 및 aging 제어를 사용한다. User-visible emission을 버퍼링하지 않는다. 샘플러, KV ownership, EOS, rejection 경로는 Native에 남긴다. [구현과 제어점](../sd_pdv_phase9/scheduler_design.md)을 참조한다.

DFlash K15, 3GPU Agg, QPS 6.4 개발 trace에서 SASS는 표본 iteration 270개 중 14개에서 실제 running 순서를 바꿨다. 이 수는 선택한 요청 집합의 변화와 같지 않다. 같은 SASS 상태에서 S5 cap을 별도로 계산한 그림자 대조에서는 15/270개의 cap이 달랐다. 3/270개에서는 실제 실행한 Prefill 위치 수가 그 S5 cap보다 컸다. 이는 같은 입력 상태에 대한 정책 비교다. 다른 정책으로 실제 실행한 결과가 아니다. Native 2P/1DV의 cap 차이는 1/97개였다. Prefill cap을 2,048로 맞춘 Graph 2PV/1D에서는 9/96개였다. 그중 4개에서 실제 실행한 Prefill 위치 수가 S5 cap을 넘었다. 초기 Graph 설정의 S5 그림자 값은 수집하지 않았다.

동일 Agg 개발 대조에서 SASS 정책 계산의 표본 중앙값은 78.65 µs였다. S5는 73.12 µs였다. SASS의 표본에는 270개, S5의 표본에는 271개의 nonempty iteration이 있었다. 계산 시간에는 상태 읽기, 우선순위 계획 및 admission 선택이 들어간다. 전체 serving CPU 또는 사용자 latency에 대한 overhead로 해석하지 않는다.

2GPU, 1K 입력과 1,024 고정 출력의 Batch-invariant 검증에서 DFlash K15와 EAGLE3 K5는 Agg 및 P/DV 각각 48/48건이 같은 TP1 Target AR와 전 토큰 일치했다. DFlash의 Natural EOS에서는 Agg, P/DV, Graph PV/D가 각각 48/48건 일치했다. EAGLE3의 Natural EOS는 Agg와 P/DV가 각각 48/48건 일치했다. 이 검증은 stochastic exactness를 의미하지 않는다.

DFlash의 세 배치에서 취소도 검증했다. 각 배치에서 한 스트림을 일곱 토큰에서 닫았다. 나머지 일곱 요청은 완료했다. 취소한 동일 입력을 다시 보냈을 때 128/128 출력 토큰이 Target AR와 일치했다. 취소 검증의 완료율은 일반 서빙 순위에 포함하지 않는다.

GPU 0–2의 첫 지속 실행에서 SASS는 1,280/1,280건을 충족했다. 개발에서 고른 Agg 정적 Prefill cap은 1,277/1,280건을 충족했다. Goodput은 각각 6.210 및 6.196 req/s였다. SASS의 burst-gap p95는 67.971 ms였다. 정적 cap은 106.939 ms였다. SASS의 TTFT p95는 499.783 ms, E2E p95는 2,544.935 ms였다. 정적 cap에서는 각각 478.758 ms와 2,497.137 ms였다. 이 첫 대조에서는 고정 예산 대비 burst gap이 감소했다. Goodput 차이는 약 0.24%였다. 한 시작의 결과만으로 S5 대비 SD-specific 이득을 판정하지 않는다.

별도로 봉인한 정적 global 2,048도 같은 GPU에서 실행했다. 1,278/1,280건이 통과했다. Goodput은 6.200 req/s였다. Burst-gap p95는 66.686 ms로 SASS와 비슷했다. E2E p95는 2,476.600 ms였다. 따라서 67.971 ms의 SASS 결과는 정적 Prefill cap 대비 개선이지만, 정적 global 상한을 충분히 튜닝했을 때도 유지되는 개선은 아니다.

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

## 관련 연구

[Reservoir](https://arxiv.org/abs/2612.10091)는 cumulative deadline slack을 chunked Prefill에 사용한다. [VelServe](https://arxiv.org/abs/2611.18392)는 관측한 iteration tail을 이용해 mixed batch의 Prefill 일을 조절한다. Deadline이나 Prefill cap 자체는 신규 기여로 보지 않는다. [ForeSpark](https://arxiv.org/abs/2611.13442)는 Draft 및 Verify 예산을 공동으로 배분한다. Phase IX의 SASS는 K를 고정하고 discrete admission과 request order를 비교한다. 신규 기여 판정에는 강한 S4 및 S5 대비 실제 추가 이득이 필요하다.
