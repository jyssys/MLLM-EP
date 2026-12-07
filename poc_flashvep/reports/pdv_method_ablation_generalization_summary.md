# Method Ablation과 일반화

## 2/3/4GPU의 독립 Core 중간 집계

Core의 같은 봉인 SHA를 사용하는 14개 실제 시작을 모았다.
12개 시작에 적격 배치가 있었다.
상태는 `MEASURED_ONLINE / FINAL_HELD_OUT`이다.
이는 하나의 공통 방법에서 서로 다른 부하를 14개 뽑은 것이 아니다.
같은 2GPU 조건의 독립 서버 시작도 포함한다.
Broad 및 이후 별도 확인은 이 표에 넣지 않았다.

| 잠근 선택기 | 적격 누락 | 부적격 선택 | Median Regret | p95 Regret | Worst Regret |
|---|---:|---:|---:|---:|---:|
| A0 기본 Phase 비용, Replay 없음 | 1/12 | 3/14 | 0.00% | 48.59% | 100.00% |
| A1 Search 수요, Replay 없음 | 0/12 | 2/14 | 0.00% | 6.00% | 6.53% |
| A6 Queue | 2/12 | 0/14 | 0.32% | 100.00% | 100.00% |
| A7 Queue + Feedback | 2/12 | 0/14 | 0.32% | 100.00% | 100.00% |
| A14 국소 안정 창 보완 | 2/12 | 1/14 | 0.00% | 100.00% | 100.00% |
| B6 TriInfer-style, 최대 K=3 | 2/12 | 4/14 | 4.88% | 100.00% | 100.00% |
| B7 경험적 선택 및 별도 가드 | 2/12 | 2/14 | 0.00% | 100.00% | 100.00% |

B6는 실제 Match Replay를 실시한 셀과 역사 Trace만 있는 셀을 모두 포함한다.
따라서 이 표를 동일 Native Replay 예산의 효과로 사용하지 않는다.
A0 K=3 자체의 적격 비교는 11개 시작이다.
M2에는 A0의 별도 K=3 실측 Replay가 없었다.

A1과 A0의 주 선택이 달랐던 시작은 M2 ThinkPRM 한 개였다.
이 시작은 A1이 PV/D를, A0가 Agg를 골랐다.
A1의 Tail Regret 차이는 큰 실패 한 건을 피한 결과다.
단일 Verifier 조건의 성공을 보편적 개선으로 해석하지 않는다.
최종 주 모델은 사전에 선택한 A0다.
이 결과를 확인한 뒤 A1로 바꾸지 않았다.

A14의 Queue 순 변화 중앙 절대 오차는 22개 비교에서 12.30%p였다.
같은 비교의 A0는 32.18%p였다.
두 방식의 관측 안정 분류 일치는 모두 20/22개였다.
더 작은 크기 오차가 더 낮은 배치 Regret으로 이어지지 않았다.
A6와 A7의 이 부분집합 선택 결과가 같았다.
Feedback Feature의 독립적인 선택 이득은 입증하지 못했다.

별도로 M2의 같은 Beam과 유효 마감 시각을 사용한 새 문제 대조를 등록했다.
두 수집의 문제 Hash 교집합은 0개다.
정확히 동일한 A0, A1 및 B7의 기존 세 배치 선택을 비교한다.
M5와 4GPU 반복을 모두 마친 뒤 시간이 남을 경우에만 실행한다.
이 대조는 해당 후보를 지목하게 한 위 집계와 합치지 않는다.
봉인: `design/m2_a1_new_math_confirmation_v2/frozen_receipt.json`.

집계: `review/core_batch1_snapshot/r3/evaluation.json`.

## 8GPU의 신규 예산 사전 예측 대조

Core Bundle은 2/3/4GPU로 보정했다.
8GPU 압력 보정의 네 실행을 시작하기 전에 그 Bundle로 8GPU 예측을 봉인했다.
동일한 M1 Beam 4·검증 간격 1·Offered QPS 6.75·N1,024다.
이는 `MEASURED_ONLINE / CALIBRATION`과 사전 예측의 대조다.
Broad의 최종 Held-out이 아니다.

A0, A1, A4, A6 및 A14가 Agg를 골랐다.
Agg는 30초 기준과 관측 안정 조건을 통과했다.
적격 두 배치 중 5PD/3V의 30초 완료 Goodput이 가장 높았다.
Agg와 5PD/3V의 완료 Goodput은 6.1405와 6.3956 답/s였다.
Agg를 고른 선택의 Regret은 3.99%였다.
Agg의 p95 실측은 27.482초다.
A0의 Agg p95 예측은 15.884초였다.
A6의 예측은 32.036초였다.
A14의 예측은 30.416초였다.
지연 예측 오차가 줄어도 세 모델의 실제 선택은 같았다.

Agg의 제공 요청당 실제 채점 후보는 54.706개였다.
A0는 34.488개로 예측했다.
A1 및 A6/A14는 54.344개로 예측했다.
후보 수의 상대 오차는 36.96%에서 0.66%로 줄었다.
정확한 후보 수가 정확한 용량이나 배치 선택을 보장하지 않았다.

A6/A14는 Agg의 유효 용량을 3.748 req/s로 추정했다.
같은 조건에서 6.75 req/s를 제공했고 7.112 req/s가 실제 도착했다.
두 모델의 Agg Queue 성장 예측은 +44.48%였다.
내부 창의 관측 순 변화는 −0.28%였다.
두 모델은 별도의 Reasoning SLO 분류로 Agg를 적격 선택했다.
용량 추정과 최종 적격 선택은 같은 판정이 아니다.
한 부하의 관측 안정만으로 최대 용량이 얼마인지 알 수 없다.

A10은 이 셀에서 5PD/3V를 선택했다.
A8은 30초 완료가 918/1,024건인 Full을 선택해 Regret 100%를 기록했다.
이 단일 일반화 진단을 보고 모델을 다시 선택하지 않았다.
측정 전 봉인, Scope, Suite 및 원본의 결합은 `review/auto_pressure8/zero_budget_audit.json`에 있다.
봉인의 SHA-256은 `0cea8b42bd3535a7ce474fa6e15268416420c28a07adbdbfc1b34d1e3657ff44`다.

## 혼합 Search의 4GPU 개발 대조

이 결과는 `MEASURED_ONLINE / DEVELOPMENT`다.
M1은 Qwen3-8B BF16과 Qwen2.5-Math-PRM-7B를 사용했다.
GPU 4–7에서 각 배치의 Native 서버를 한 번 시작했다.
각 Arm은 512개 요청을 처리했다.
모든 16개 Arm이 Worker별 Warm-up과 측정 중 JIT 검사에 통과했다.
같은 배치의 네 Arm은 같은 서버 시작에서 순서대로 실행했다.
Search 순서를 교차하지 않았다.

순수 Beam 4는 매 Semantic Step에서 검증했다.
혼합 부하는 같은 Beam 요청 256개와 BoN4 요청 256개를 사용했다.
도착 유형별로 문제 순서와 Arrival Trace를 고정했다.
Offered QPS는 4.50이다.
실제 도착률은 Constant 4.500과 Bursty 4.454 req/s였다.
이 비교에서 Search 종류는 실험 변수다.
Search 간 차이는 동일 작업량의 배치 효과가 아니다.

| 도착 | Search | 배치 | Final p95 (s) | 30초 검증 완료 | 30초 검증 완료 GP (답/s) | 내부 창 안정성 |
|---|---|---|---:|---:|---:|---|
| Constant | Beam | Agg DP4 | 36.044 | 447/512 | 3.3380 | `STABLE_OBSERVED` |
| Constant | Beam | 2PD/2V | 21.327 | 512/512 | 3.9534 | `STABLE_OBSERVED` |
| Constant | Beam | 3PD/1V | 80.302 | 105/512 | 0.5710 | `UNSTABLE_OBSERVED` |
| Constant | Beam | 1P/1D/2V | 82.667 | 100/512 | 0.5433 | `UNSTABLE_OBSERVED` |
| Constant | 혼합 | Agg DP4 | 22.186 | 511/512 | 3.8898 | `STABLE_OBSERVED` |
| Constant | 혼합 | 2PD/2V | 18.801 | 512/512 | 3.9621 | `STABLE_OBSERVED` |
| Constant | 혼합 | 3PD/1V | 18.636 | 512/512 | 3.9328 | `STABLE_OBSERVED` |
| Constant | 혼합 | 1P/1D/2V | 141.755 | 205/512 | 0.9828 | `UNSTABLE_OBSERVED` |
| Bursty | Beam | Agg DP4 | 34.110 | 460/512 | 3.3935 | `CAPACITY_UNCERTAIN` |
| Bursty | Beam | 2PD/2V | 22.100 | 512/512 | 3.9144 | `CAPACITY_UNCERTAIN` |
| Bursty | Beam | 3PD/1V | 76.907 | 109/512 | 0.5967 | `UNSTABLE_OBSERVED` |
| Bursty | Beam | 1P/1D/2V | 78.474 | 107/512 | 0.5844 | `UNSTABLE_OBSERVED` |
| Bursty | 혼합 | Agg DP4 | 21.743 | 510/512 | 3.8669 | `CAPACITY_UNCERTAIN` |
| Bursty | 혼합 | 2PD/2V | 18.876 | 512/512 | 3.9262 | `CAPACITY_UNCERTAIN` |
| Bursty | 혼합 | 3PD/1V | 17.470 | 512/512 | 3.8412 | `CAPACITY_UNCERTAIN` |
| Bursty | 혼합 | 1P/1D/2V | 139.734 | 216/512 | 1.0410 | `UNSTABLE_OBSERVED` |

3PD/1V의 Constant 대조에서 유효 검증 요청당 평균 채점 후보는 54.93개에서 29.50개로 줄었다.
같은 요청당 평균 생성량은 1,911.15에서 2,393.42 Tokens로 늘었다.
V의 Native Queue 평균은 5,137.23 ms에서 147.80 ms로 줄었다.
1P/1D/2V에서는 같은 혼합으로 D의 Native Queue 평균이 2,283.65 ms에서 5,311.76 ms로 늘었다.
두 Queue는 각 Native Worker가 처리한 Sequence의 평균이다.
물리 GPU 서비스 시간이나 요청 Critical Path의 평균을 뜻하지 않는다.
3PD/1V의 Constant Generator Prefix Hit는 순수 Beam 5,190,016/7,441,130과 혼합 2,556,288/3,746,016 Tokens였다.
V의 Prefix Query와 Hit는 모두 0이었다.

Constant Arm의 내부 창 3개는 각각 26.496초였다.
순수 Beam의 3PD/1V는 창별로 178.21–182.44 후보/s를 V에 제출했다.
V 완료율은 165.95–167.68 후보/s였다.
창의 시작부터 끝까지 미완료 V Group은 38개에서 221개로 늘었다.
같은 배치의 혼합 부하에서는 제출과 완료가 모두 128.77–131.53 후보/s 범위였다.
미완료 V Group은 첫 창 시작과 마지막 창 끝에서 각각 3개였다.
순수 Beam의 2PD/2V는 같은 Trace의 내부 창에서 246.07–250.87 후보/s를 완료했다.
이는 설치한 Worker Pool의 유효 완료율이다.
단독 V GPU의 최대 용량은 아니다.

순수 Beam의 3PD/1V에서 사용자 QPS에 전체 완료 요청의 평균 채점 후보 수를 곱하면 약 247.16 후보/s다.
실제 내부 창의 제출은 그보다 적었다.
Live Search에서는 V 응답을 받아야 다음 분기가 생성된다.
따라서 관측된 V 입력률을 Search의 외생 수요로 취급하지 않는다.
이 비교로 Feedback만의 독립 효과를 입증할 수 없다.

혼합 부하에서는 두 도착 유형 모두 3PD/1V의 Final p95가 가장 짧았다.
두 유형 모두 2PD/2V의 30초 검증 완료 Goodput이 가장 높았다.
따라서 지연 순위와 완료 Goodput 순위를 분리한다.
Bursty Trace에서 불확실 판정을 받은 배치의 지속 가능 용량은 확인하지 못했다.
원시 정확도와 검색량은 보존했다.
이 단일 시작으로 품질 비열등성이나 혼합 일반화를 판정하지 않는다.

출처: `m1_dev_mixed_4g`의 Native 원시 Trace와 `review/m1_mixed4_2255/runs.json`.
Figure와 포인트별 입력 및 Arm SHA는 `fig23b_search_mix_capacity`에 저장한다.

### 이 대조를 보지 않은 후보의 예측

21:49의 중간 Bundle을 고정해 사용했다.
이 Bundle의 Fit에 위 16개 Arm은 없다.
각 셀의 비교 대상은 같은 네 실측 배치다.
4개 셀 모두 Reasoning 적격 배치가 있었다.
아래 Regret은 측정한 후보에 한정한다.
이 결과는 모델 개발 진단이다.

| 선택기 | 적격 배치 누락 | Median Regret | Worst Regret |
|---|---:|---:|---:|
| A0 단계 비용 | 2/4 | 50.91% | 100.00% |
| A1 검색 수요 | 0/4 | 0.37% | 2.17% |
| A4 공동 용량 | 2/4 | 50.91% | 100.00% |
| A6 지속 Queue | 2/4 | 50.91% | 100.00% |
| A8 보수적 용량 경고 | 4/4 | 100.00% | 100.00% |
| A13 국소 포화 처리율 | 0/4 | 0.76% | 1.83% |
| A14 국소 안정 창 보완 | 0/4 | 0.76% | 1.83% |
| B6 TriInfer-style, 역사 Short 보정 | 2/4 | 50.91% | 100.00% |
| B1 고정 Hybrid | 0/4 | 0.00% | 0.00% |
| B7 경험적 보정 선택 | 0/4 | 0.00% | 0.00% |

A4와 A6은 네 셀 모두 Agg를 골랐다.
두 순수 Beam 셀에서는 Agg가 30초 기준을 놓쳤다.
B1과 B7은 네 셀 모두 2PD/2V를 골랐다.
국소 포화 Feature는 A6의 두 선택 오류를 피했다.
더 단순한 A1도 두 오류를 피했다.
A14는 16개 평가 Arm 중 부적격 Arm 6개를 적격으로 예측했다.
A13은 부적격 Arm 8개를 적격으로 예측했다.
두 후보는 네 셀에서 같은 배치를 선택했다.
이 범위에서 A13과 A14는 B7보다 낫지 않았다.
이 대조에는 양쪽 선택기의 실제 Matched Replay가 없다.

예측 대조: `review/m1_mixed4_2255/previous_model_prediction/evaluation.json`.

## 같은 Search 혼합의 3GPU 개발 대조

같은 M1을 GPU 0–2에서 사용했다.
Offered QPS는 3.50이다.
실제 도착률은 Constant 3.500 및 Bursty 3.568 req/s였다.
도착 유형마다 같은 요청과 도착 시각을 네 배치에 사용했다.
각 배치의 네 Arm은 같은 Native 시작에서 순서대로 실행했다.
모든 16개 Arm이 Warm-up과 측정 중 JIT 검사에 통과했다.

| 배치 | Constant Beam 30초 완료 | Constant 혼합 30초 완료 | Bursty Beam 30초 완료 | Bursty 혼합 30초 완료 |
|---|---:|---:|---:|---:|
| Agg DP3 | 445/512 | 509/512 | 433/512 | 508/512 |
| 2PD/1V | 228/512 | 512/512 | 260/512 | 512/512 |
| 1PD/2V | 171/512 | 286/512 | 162/512 | 270/512 |
| 1P/1D/1V | 206/512 | 285/512 | 224/512 | 273/512 |

순수 Beam에는 두 도착 유형 모두 30초 적격 배치가 없었다.
혼합 Constant에서 2PD/1V의 Final p95는 18.201 s였다.
같은 Trace의 Agg는 23.622 s였다.
30초 검증 완료 Goodput은 3.1954와 3.1030 답/s였다.
혼합 Bursty의 두 p95는 18.309 s와 24.412 s였다.
Goodput은 3.2995와 3.2367 답/s였다.
두 혼합 Trace에서 Agg와 2PD/1V는 모두 `STABLE_OBSERVED`였다.
3GPU 결과를 4GPU 대비 배치 속도 효과로 해석하지 않는다.

21:49의 중간 Bundle은 이 16개 Arm을 학습하지 않았다.
A1과 B7은 혼합 두 셀에서 2PD/1V를 선택했다.
두 선택기의 혼합 Regret은 0%였다.
A6와 A14는 혼합에서 Agg를 골랐다.
두 모델의 Worst Regret은 2.89%였다.
A1, A6, A14, B7은 순수 Beam 두 셀에서는 모두 부적격 배치를 선택했다.
A8은 순수 Beam을 보류했지만 적격 혼합 두 셀도 보류했다.
이 대조에서는 더 복잡한 모델이 단순 A1 또는 B7보다 낫다는 근거가 없다.

원본은 `m1_dev_mixed_3g`다.
집계와 예측 대조는 `review/m1_mixed3_2350`이다.

## M5 TP2 Agg와 TP1 분리의 첫 대조

Qwen3-14B와 Llemma Reward-34B를 H100 GPU 4–7에서 사용했다.
두 배치 모두 Generator Replica 2개 및 V Replica 2개다.
총 명시적 KV는 Generator 24 GiB와 V 8 GiB로 맞췄다.
Worker당 Sequence 제한도 각각 48과 24로 맞췄다.
Agg는 두 모델 모두 TP2다.
2PD/2V는 각 Worker가 단일 GPU를 사용한다.
이 대조는 Colocation과 TP를 함께 바꾼다.
Colocation만의 인과 효과가 아니다.

같은 표 행의 두 Arm은 도착 및 Search Trace가 일치한다.
서로 다른 행의 Trace는 일치하지 않는다.
모든 Arm이 Warm-up과 Shape JIT 검사를 통과했다.
각 배치는 Native 시작 한 번을 사용했다.

| Offered QPS | 요청 | Agg → 2PD/2V Final p95 (s) | Agg → 2PD/2V 60초 완료 | Agg → 2PD/2V 60초 GP (답/s) |
|---:|---:|---:|---:|---:|
| 2.50 | 96 | 65.757 → 28.188 | 87/96 → 96/96 | 0.8703 → 1.3791 |
| 4.00 | 96 | 92.835 → 33.388 | 30/96 → 96/96 | 0.2558 → 1.5339 |
| 4.00 | 512 | 298.211 → 106.672 | 28/512 → 185/512 | 0.0661 → 0.8187 |

QPS 4.00의 N96에서는 두 배치 모두 모든 요청을 검증했다.
정답은 Agg 80/96 및 2PD/2V 79/96이었다.
요청당 평균 채점은 Agg 30.74개와 2PD/2V 30.72개였다.
평균 노출 Host 경로에서 PD는 38.735 s에서 10.129 s로 줄었다.
V는 27.594 s에서 7.097 s로 줄었다.
이 값은 Queue와 RPC를 포함한다.
물리 GPU 서비스 시간은 아니다.
같은 QPS의 N512에서 검증 완료는 119/512와 511/512였다.
긴 Arm의 Final p95는 서로 다른 완료 집합에서 계산했다.
따라서 그 p95 차이를 동일 완료 수준의 속도 개선으로 쓰지 않는다.
N512의 관측 안정성은 두 배치 모두 `UNSTABLE_OBSERVED`였다.
내부 창 완료는 22/379에서 159/379로 늘었다.
두 배치 모두 N512에서 60초 적격 기준을 놓쳤다.
이 비교로 해당 QPS의 지속 서비스가 가능하다고 판단하지 않는다.
이 결과는 검증기나 Optimizer의 일반화 판정이 아니다.

원본: `m5_cal_tp_agg_4g`와 `m5_cal_tp_4g/hybrid_2g2v_tp1`.
집계: `review/m5_first_tp_comparison_2341/runs.json`.

## 기존 수학 경시 문제와 채점 진단

M1의 Agg DP2와 PD/V를 GPU 0–1에서 비교했다.
각 대조는 같은 Load Trace의 48개 요청을 사용했다.
모든 Arm이 48/48건을 30초 안에 유효하게 검증했다.
각 배치는 한 번 시작했다.
이 문제는 과거 실험과 겹친다.
독립 Hold-out 또는 도메인 일반화 결과가 아니다.

| 문제 | Search | Offered QPS | 고유 문제 | Agg → PD/V Final p95 (s) | Agg → PD/V 기록 정답 |
|---|---|---:|---:|---:|---:|
| AIME 2024 | Beam4, 간격 1 | 1.10 | 30 | 27.528 → 21.495 | 12/48 → 9/48 |
| AIME 2025 | Beam4, 간격 4 | 1.25 | 30 | 17.844 → 18.867 | 8/48 → 10/48 |
| AMC 2023 | BoN4 | 1.50 | 40 | 14.022 → 17.471 | 0/48 → 0/48 |

세 행은 문제, Search 및 QPS가 다르다.
같은 Workload에서 Search만 바꾼 Crossover 증거로 사용하지 않는다.
AIME 2024에서는 지연이 줄었지만 PD/V의 기록 정답률은 Agg보다 6.25%p 낮았다.
품질 보존의 근거로 사용하지 않는다.

AMC의 원본 Manifest는 64개 Load 행의 정답을 모두 정수값의 소수 표기로 저장했다.
원본 채점기에서 같은 출력 `\boxed{7}`은 정답 `7.0`에서 실패했다.
정답 문자열만 `7`로 바꾸자 통과했다.
원본 Run과 Manifest의 SHA-256을 확인했다.
같은 요청 ID에 해당하는 정답만 사용했다.

별도 `CORRECTNESS_ONLY` 감사에서 이미 추출한 답의 정수 표기만 비교했다.
Agg와 PD/V 모두 30/48건이 정답이었다.
두 배치 모두 추출 답이 없는 요청은 14/48건이었다.
누락 답과 수학 표현은 재해석하지 않았다.
30초 내 정답인 유효 검증 Goodput은 각각 0.6803 및 0.6716답/s였다.
이 값은 기존 시간과 별도 채점을 결합한 값이다.
새 온라인 실행 또는 품질 비열등성 결과가 아니다.
원본 채점기와 Native 결과는 변경하지 않았다.

원본: `m1_dev_contest_2g`.
별도 감사: `review/m1_contest_0012/amc23_offline_numeric_audit.json`.

## M2의 생성형 Verifier 배치 보정

GPU 6–7에서 Qwen3-8B와 ThinkPRM-14B를 사용했다.
Agg DP2, PD/V 및 PV/D를 각각 한 번 시작했다.
각 Search 및 QPS의 배치는 같은 48개 요청과 Arrival Trace를 사용했다.
모든 Arm이 Warm-up과 Shape JIT 검사에 통과했다.
모두 관측 안정성은 불확실했다.
Critique 한도는 4,096 Tokens였고 Verdict는 별도 요청이었다.

| Search, Offered QPS | 배치 | Final p95 (s) | 180초 완료 | 180초 GP (답/s) | 240초 완료 |
|---|---|---:|---:|---:|---:|
| Beam2 간격 4, 0.09 | Agg DP2 | 252.313 | 31/48 | 0.0461 | 43/48 |
| Beam2 간격 4, 0.09 | PD/V | 185.692 | 43/48 | 0.0689 | 48/48 |
| Beam2 간격 4, 0.09 | PV/D | 198.334 | 42/48 | 0.0650 | 48/48 |
| Beam2 간격 4, 0.14 | Agg DP2 | 279.758 | 26/48 | 0.0475 | 34/48 |
| Beam2 간격 4, 0.14 | PD/V | 235.408 | 29/48 | 0.0582 | 45/48 |
| Beam2 간격 4, 0.14 | PV/D | 268.613 | 24/48 | 0.0468 | 42/48 |
| BoN2, 0.14 | Agg DP2 | 103.685 | 48/48 | 0.1260 | 48/48 |
| BoN2, 0.14 | PD/V | 66.133 | 48/48 | 0.1263 | 48/48 |
| BoN2, 0.14 | PV/D | 63.886 | 47/48 | 0.1239 | 47/48 |

48건에서 90% 적격에 필요한 최소 완료 수는 44건이다.
검사한 두 Beam 부하에는 180초 적격 배치가 없었다.
QPS 0.09의 PD/V는 한 건 차이로 기준을 놓쳤다.
240초 감도 분석에서는 적격 배치가 생겼다.
이는 180초 프로필의 성공으로 바꾸지 않는다.
BoN2의 가장 짧은 p95는 PV/D였다.
같은 BoN2에서 가장 높은 180초 완료 Goodput은 PD/V였다.

QPS 0.14 Beam의 Critique 한도 도달은 Agg 24/47건, PD/V 28/48건, PV/D 26/48건이었다.
유효 검증을 완료한 요청을 분모로 썼다.
같은 Beam의 V 노출 Host 경로 비중은 Agg 90.86%, PD/V 95.72%, PV/D 95.68%였다.
이 비중은 V의 Kernel 점유율이 아니다.
다른 모델의 Decoder 용량으로 일반화하지 않는다.
이 범위는 Held-out 성능이나 품질 비열등성 평가가 아니다.

원본: `m2_dev_gen_2g`.
집계: `review/m2_generative_complete_0231/runs.json`.

## M2의 독립 배치 선택

M2의 N48 홀드아웃에서는 사전에 고정한 A0가 부적격 Agg를 선택했다.
해당 Cell에서 A1의 선택은 180초 완료 Goodput이 가장 높은 PV/D였다.
후행 Feature를 추가한 A2 및 A4는 부적격 Agg를 골랐다.
A6, A7 및 A14는 적격 배치가 있는데도 보류했다.
이 Verifier에는 과부하 위험을 더 강하게 반영할 때 False Infeasible이 늘 수 있다.
하나의 최종 Cell에서 관측한 Ablation 결과다.
배포 모델을 사후에 A1으로 변경하지 않았다.
실제 Short Replay를 사용하지 않은 B6은 PD/V였다.
B7과 보조 가드도 PD/V였다.
PV/D는 이 세 정책보다 180초 완료 Goodput이 10.44% 높았다.
최종 Raw Quality의 비열등성을 입증하지 못했다.

자료: `review/auto_m2_think_2g/r3/evaluation.json`.

이 관측 뒤 M4의 A1 판정 기준을 별도로 기록했다.
M4 최종 응답은 등록 시점에 없었다.
원래 후보 집합과 180초 기준을 유지한다.
주 모델은 여전히 A0다.
등록 Receipt는 `design/think_a1_transfer.json`이다.

## GPQA-Diamond: 생성형 검증의 품질 선별

M4의 CoT, BoN2 및 Beam2를 같은 Science Calibration 문제 24개에 실행했다.
Offered QPS는 0.085, Realized QPS는 0.1144였다.
GPU 4–5의 같은 PD/V 상주 구성을 사용했다.
보정 문제와 별도 보류 문제를 나눴다.
출처는 [고정 GPQA-Diamond Revision](https://huggingface.co/datasets/fingertap/GPQA-Diamond/tree/68be7564497676e07a77a042fdb587deb88c51c3)이다.

| Search | 정답 / Offered | 유효 검증 | Final p95 (s) | Critique 한도 | Warm/JIT |
|---|---:|---:|---:|---:|---|
| CoT | 10/24 | 검증 없음 | 17.918 | 해당 없음 | 적격 |
| BoN2 | 10/24 | 24/24 | 76.326 | 6/24 | 적격 |
| Beam2, 간격 4 | 8/24 | 24/24 | 352.385 | 18/24 | DIAGNOSTIC |

BoN2는 기록한 첫 후보만 쓰면 11/24건이 정답이었다.
기록 후보 중 하나 이상 정답인 요청은 14/24건이었다.
실제 선택은 10/24건이었다.
따라서 Verifier가 이 도메인의 정답 선택을 개선했다고 주장하지 않는다.
BoN2는 사전 등록한 유효 검증 및 CoT 대비 원시 정확도 보류선만 통과했다.
Beam은 CoT보다 8.33%p 낮았고 측정 중 JIT도 발생했다.
이 설정의 Beam은 Science Hold-out에 사용하지 않는다.
BoN2는 별도 N32 Science Hold-out을 Core 모델과 등록했다.
이 작업은 M5 최종 실험 이후의 예약이다.
실제 완료 전에는 도메인 일반화의 근거가 아니다.

자료: `review/science_screen_0412/runs.json`.

## M4 Math 보정: 생성형 V의 안정성 및 완료율

Qwen3-14B와 ThinkPRM-14B를 GPU 6–7에서 실행했다.
한 배치에서 세 Search 조건을 순서대로 실행했다.
세 배치의 총 9개 Arm이 Warm 및 JIT Gate를 통과했다.
각 Arm은 N48이다.
Critique 한도는 4,096 Tokens다.
원래 예약은 Lock에서 실패했다.
같은 설정의 늦은 등록이 실제 9개 Arm을 완료했다.

| Search, Offered QPS | 배치 | Final p95 (s) | 180초 완료 | 240초 완료 | 정답 / Offered | 관측 안정성 |
|---|---|---:|---:|---:|---:|---|
| Beam2 간격 4, 0.08 | Agg | 341.700 | 26/48 | 37/48 | 35/48 | UNSTABLE_OBSERVED |
| Beam2 간격 4, 0.08 | PD/V | 219.218 | 39/48 | 46/48 | 36/48 | CAPACITY_UNCERTAIN |
| Beam2 간격 4, 0.08 | PV/D | 207.910 | 37/48 | 47/48 | 38/48 | UNSTABLE_OBSERVED |
| Beam2 간격 4, 0.13 | Agg | 328.300 | 15/48 | 31/48 | 37/48 | UNSTABLE_OBSERVED |
| Beam2 간격 4, 0.13 | PD/V | 341.174 | 7/48 | 21/48 | 38/48 | UNSTABLE_OBSERVED |
| Beam2 간격 4, 0.13 | PV/D | 369.376 | 4/48 | 13/48 | 37/48 | UNSTABLE_OBSERVED |
| BoN2, 0.13 | Agg | 147.073 | 48/48 | 48/48 | 37/48 | UNSTABLE_OBSERVED |
| BoN2, 0.13 | PD/V | 71.034 | 48/48 | 48/48 | 36/48 | STABLE_OBSERVED |
| BoN2, 0.13 | PV/D | 74.621 | 48/48 | 48/48 | 37/48 | CAPACITY_UNCERTAIN |

Realized QPS는 0.0831 및 0.1351이었다.
0.13의 BoN2 세 Arm은 같은 347.981초의 도착 구간이었다.
내부 세 창의 도착은 10, 12, 13건이었다.
같은 창의 Agg 완료는 11, 9, 8건이었다.
PD/V는 10, 11, 15건이었다.
PV/D는 9, 10, 15건이었다.
이는 Window별 유효 완료 수다.
Window 이전에 들어온 요청도 해당 Window에서 완료될 수 있다.

BoN2의 세 배치는 모두 180초를 통과했다.
PD/V만 내부 안정 조건도 충족했다.
Agg의 관측 불안정은 이 한 Trace의 분류다.
상시 용량이나 물리 GPU 병목을 입증하지 않는다.
각 내부 창의 도착 수가 10–13건이므로 변동성에 유의한다.
이 부하의 BoN2 완료 Goodput은 Agg 0.12140, PD/V 0.12172, PV/D 0.12878답/s였다.
가장 짧은 p95와 가장 높은 완료 Goodput의 배치는 다르다.
이 측정은 별도 보정이다.
아직 M4의 봉인된 최종 홀드아웃이 아니다.

원본: `m4_dev_gen_reservation_2g_late`.
집계: `review/m4_gen_complete_0449`.

## 2GPU 중간 합계의 범위

04:08 KST에 완료한 Core 2GPU의 39개 Arm을 집계했다.
열 개 시작 중 아홉 시작에 적격 배치가 있었다.
Replay 없는 A1의 적격 누락은 0/9였고 최악 Regret은 5.58%였다.
Replay 없는 A0의 적격 누락은 1/9였고 최악 Regret은 100%였다.
B7 및 보조 가드도 각각 1/9와 100%였다.
이 차이는 표시한 2GPU 시작에서 관측한 Ablation 결과다.
최종 부하 전체 성능 또는 사전에 선택한 정책의 개선과 다르다.
M2는 실제 Match Replay를 쓰지 않았다.

자료: `review/core_interim_0408/r3/evaluation.json`.

## Broad 6GPU에서 Search 수요가 바꾼 선택

M1 6GPU의 3PD/3V는 제공 요청당 평균 54.709개 후보를 실제 점수화했다.
A0와 A1은 같은 512개 요청을 대상으로 했다.
A0의 후보 수 예측은 34.488개였고, A1은 54.344개였다.
3PD/3V에서 상대 오차는 각각 36.96%와 0.67%였다.
A0의 같은 배치 예상 완료 Goodput 3.4977답/s는 Agg의 3.6963답/s보다 5.37% 낮았다.
A1은 각각 3.5393답/s와 3.5894답/s를 예상했다.
차이가 사전 등록한 2% 이내였으므로 A1은 더 짧은 예상 p95의 3PD/3V를 골랐다.
A1이 예상한 완료 Goodput은 실측보다 낮았다.
관측 최고 완료 Goodput은 3PD/3V의 4.7560답/s였다.
B7과 고정 Hybrid B1도 같은 배치였다.
이 셀은 논리 수요 모델의 추가 선택 효과를 보여 준다.
같은 강한 두 기준선을 이겼다는 증거는 아니다.

M4에서는 A0와 A1이 같은 PD/V를 골랐다.
고정 B1도 같은 결과였다.
M2의 단일 배치 변화가 생성형 Verifier 전체에 일반화되지는 않았다.
집계: `review/collect_broad_first_confirm/r3/evaluation.json`.

M2의 A1 선택은 별도의 새 Math 문제 48개로 확인하려 했다.
원래 M2 홀드아웃과 문제 SHA가 하나도 겹치지 않는 집합이다.
Agg, PV/D 및 PD/V를 같은 GPU 4–5에서 실행하도록 봉인했다.
Scope는 GPU를 예약하기 전에 Lock 대기 실패로 끝났다.
그 확인에는 Native 결과가 없었다.
이는 A1의 성능 또는 정확도 실패가 아니라 `BLOCKED`다.
첫 M2의 A1 결과를 독립 재현으로 표시하지 않는다.
기록: `leases/m2_confirm_new_math_2g_r1.json`.

## 최종 Core에서 유지한 범위

106개 Arm에서 A1은 A0보다 D Token과 V 입력 Token의 중앙 절대 상대 오차를 낮췄다.
D Token은 19.84%에서 2.90%, V 입력 Token은 34.15%에서 2.31%로 줄었다.
Core 적격 20개 시작에서 누락은 A0 한 개와 A1 0개였다.
A1의 p95 Regret은 6.97%였고 Worst Regret은 15.35%였다.
최악의 적격 사례는 84개 보류 MATH-500의 Agg 선택이다.
같은 조건의 고정 B1, B7 및 역사 보정 B6는 모두 측정 최선인 PD/V를 골랐다.

AIME 2026에는 적격 배치가 없었다.
그 셀에서 A1은 Agg의 V 후보 수 오차를 1.21%로 줄였다.
하지만 D Token을 48.56%, V Token을 41.01% 낮게 예측했다.
Agg의 실제 p95 65.497초를 35.291초로 예측했다.
검색 구조의 일반화와 Reasoning 길이의 일반화를 구분한다.
30개 고유 문제의 반복은 128개의 독립 품질 표본이 아니다.

Broad에서 A1은 6GPU의 선택을 보완했다.
8GPU의 JIT가 있는 Agg 선택은 유지했다.
Broad에서 A1의 적격 누락은 1/4였다. 고정 B1은 0/4였다.
A1은 최종 봉인 주 모델로 승격하지 않았다.
출처: `review/final_core/r3/evaluation.json` 및 `review/final_broad/r3/evaluation.json`.
