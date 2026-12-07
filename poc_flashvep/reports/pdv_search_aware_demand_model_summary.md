# 검색 정책별 Native 수요

## M1의 동일 부하 대조

Qwen3-8B 및 Qwen2.5-Math-PRM-7B를 H100 2대에서 실행했다.
계측은 `MEASURED_ONLINE / CALIBRATION`이다.
Offered QPS는 3.50이다.
각 행은 1회 Native 시작 및 512건이다.
같은 검색 정책을 비교할 때 같은 문제 순서와 Seed를 사용했다.
두 검색 정책 사이의 차이는 실행 수요의 대조다.
검색 정책을 바꾼 값은 배치의 이득이 아니다.

| 배치와 정책 | G Group/유효 요청 | P Context Token | D 생성 Token | V Group | V 후보 | V 입력 Token |
|---|---:|---:|---:|---:|---:|---:|
| Agg, Beam4 간격 1 | 37.781 | 7,702.732 | 1,787.273 | 8.959 | 54.732 | 12,930.662 |
| Agg, BoN4 | 1.000 | 101.229 | 2,611.857 | 1.000 | 4.000 | 3,081.480 |
| PD/V, Beam4 간격 1 | 37.554 | 7,628.284 | 1,785.110 | 8.967 | 54.755 | 12,910.117 |
| PD/V, BoN4 | 1.000 | 101.229 | 2,607.227 | 1.000 | 4.000 | 3,076.768 |

P는 동일 Context를 다시 제출한 양을 포함한다.
이 열은 APC 뒤의 물리 Prefill Token이 아니다.
D는 폐기된 생성까지 포함한다.
V Group 및 Score한 후보는 다른 단위다.
G Group은 논리 검색 단위다.
Native HTTP 요청 수를 별도 제출 Timestamp로 센다.
PD/V Beam의 유효 완료는 511/512건이었다.
나머지 세 행은 512/512건이다.
유효 완료를 조건으로 잡으면 과부하에서 실제 요구량을 과소계상할 수 있다.

## 배치 선택에 필요한 구분

Agg BoN4는 Agg Beam4보다 D Token이 많았다.
하지만 같은 QPS에서 BoN4는 `STABLE_OBSERVED`이고, Beam4는 `UNSTABLE_OBSERVED`였다.
총 D Token만으로 이 순서를 설명하지 못한다.
Beam은 반복적인 Generation 호출 및 Verification을 사용했다.
같은 D Token 수라도 호출당 묶이는 생성 작업량이 다를 수 있다.
이 차이는 A11의 개발 Feature로 분리한다.
A11은 미래 Search 결과를 사용하지 않는다.
이 Feature 자체가 새 Optimizer의 이득을 입증하지 않는다.

원본은 `m1_cal_sustained_2g/{agg2,gen_v}`의 `beam4_1_long_high.json.gz` 및 `bon4_long_high.json.gz`다.
현재 숫자는 실행 단위당 논리 수요다.
물리 GPU-seconds와 구분한다.

## Width 및 검증 간격

M1 PD/V, H100 2대, Offered QPS 0.90에서 같은 48문제를 사용했다.
아래 네 Arm은 모두 48/48건의 유효 검증을 완료했다.
모두 Warm-up 및 Shape Gate를 통과했다.
이 결과는 초기 Calibration이며 각 Arm의 Native 시작은 1회다.

| Beam Width 및 간격 | V Group/요청 | Score 후보/요청 | V 입력 Token/요청 | D 생성 Token/요청 | D 제출 요청/Offered |
|---|---:|---:|---:|---:|---:|
| 2, 간격 1 | 8.875 | 30.625 | 6,903.521 | 1,155.958 | 21.833 |
| 4, 간격 1 | 8.896 | 54.375 | 12,349.063 | 1,695.646 | 38.250 |
| 8, 간격 1 | 8.896 | 93.708 | 21,704.521 | 2,610.875 | 65.250 |
| 4, 간격 2 | 4.958 | 22.833 | 6,019.542 | 1,459.271 | 40.667 |

Width 4와 8의 평균 V Group 수는 같았다.
Width 8은 더 많은 후보를 채점했다.
검증 간격을 1에서 2로 늘린 Arm은 V 수요가 낮았다.
해당 Arm의 D 제출 요청 수는 오히려 높았다.
따라서 모든 단계를 같은 비율로 보정하지 않는다.
각 Search의 정확도와 실행량을 따로 기록한다.

M3도 PD/V와 QPS 0.90에서 같은 48문제를 실행했다.
비교한 각 Arm은 48/48건을 검증했고 Shape JIT Gate를 통과했다.
Beam의 Width 4와 8에서 평균 V Group은 모두 8.896회였다.
평균 후보 점수화는 54.313개에서 93.646개로 늘었다.
평균 V 입력은 12,262.542에서 21,860.542 Tokens로 늘었다.
Width 4에서 검증 간격을 1에서 2로 바꾸면 후보는 54.313개에서 22.729개로 줄었다.
같은 변경의 평균 D 제출은 38.292회에서 41.250회로 늘었다.
이 방향을 8B와 14B의 고정 Search 대조에서 각각 확인했다.
M3의 Dynamic Branching 대조도 48/48건을 검증했다.
해당 정책의 평균 후보 점수화는 55.313개였다.
이 정책은 공개 FastTTS의 원본 실행과 구분한다.
원자료는 `m3_cal_intensity_2g/gen_v`에 있다.

## 같은 배치와 QPS에서 달라진 Host Critical Path

위 M1·QPS 3.50의 두 정책에서 Host Critical Path를 비교했다.
시간은 실제 Trace에서 겹치는 구간을 한 번만 센다.
Generator의 P와 D가 분리되지 않았으므로 `PD`로 기록한다.
이 값에는 Host Queueing과 RPC가 포함된다.

| 배치와 정책 | 평균 PD | 평균 V | 평균 나머지 Host | V 비중 |
|---|---:|---:|---:|---:|
| Agg, Beam4 간격 1 | 27.650 s | 3.041 s | 1.185 s | 9.54% |
| Agg, BoN4 | 7.344 s | 0.183 s | 0.022 s | 2.43% |
| PD/V, Beam4 간격 1 | 22.909 s | 2.041 s | 0.660 s | 7.97% |
| PD/V, BoN4 | 24.129 s | 0.110 s | 0.021 s | 0.45% |

이 표는 검색 정책별로 다른 완료 경로를 보여준다.
특정 단계가 실제 GPU를 점유한 비율은 계산하지 않는다.
토큰 총량과 호출 구조 중 무엇이 예측에 도움이 되는지는 Ablation으로 확인한다.

## 두 Generative Verifier 조합의 호출 분해

M2와 M4는 같은 ThinkPRM-14B를 사용한다.
Generator는 각각 Qwen3-8B와 Qwen3-14B다.
각 조합을 PD/V, QPS 0.12 및 동일 문제 16건으로 실행했다.
모든 Arm의 검증 완료는 16/16건이다.
각 배치는 Native 시작 1회다.

| 조합과 정책 | V Group | 후보 점수화 | Critique 출력 Tokens | Verdict 입력 Tokens | 평균 V Host 경로 | V 경로 비중 |
|---|---:|---:|---:|---:|---:|---:|
| M2, BoN2 | 1.000 | 2.000 | 3,211.438 | 5,080.375 | 26.895 s | 84.11% |
| M2, Beam2 간격 4 | 2.938 | 6.938 | 13,581.500 | 16,343.313 | 104.737 s | 94.58% |
| M4, BoN2 | 1.000 | 2.000 | 2,992.750 | 4,753.688 | 24.785 s | 75.26% |
| M4, Beam2 간격 4 | 3.000 | 7.000 | 13,278.250 | 16,000.563 | 114.575 s | 92.70% |

작업 단위의 분모는 유효하게 검증을 완료한 요청이다.
V Group마다 Critique 요청과 후속 Verdict 요청을 각각 제출했다.
예를 들어 M2 Beam의 실제 V HTTP는 요청당 평균 5.875회다.
같은 Arm의 후보 점수화는 평균 6.938개다.
M5의 34B Scoring V는 QPS 0.75, PD/V 및 Beam2·간격 1에서 40/40건을 검증했다.
이 Arm의 평균은 후보 31개, V 입력 7,035 Tokens 및 V Host 경로 2.713초였다.
이 값은 다른 검색 정책의 Generative V와 직접 비교할 수 있는 속도 비율이 아니다.
원본 요약은 `review/dense_pair_workstage_collection/runs.json`에 있다.

## M2에서 같은 도착으로 비교한 Beam과 BoN

GPU 6–7의 M2 Agg DP2에서 BoN2와 Beam2·간격 4를 실행했다.
두 Arm은 같은 48개 요청과 도착 Trace를 사용했다.
Offered QPS는 0.14, 실제 도착률은 0.1444 req/s였다.
Critique 한도는 두 Arm 모두 4,096 Tokens다.
Critique 뒤에는 별도 Verdict를 생성했다.
각 Arm은 같은 Native 시작에서 실행했다.

| Search | 생성 Tokens / Offered 요청 | 검증 후보 / Offered 요청 | Critique Tokens / Offered 요청 | V의 평균 노출 경로 비중 | Final p95 (s) | 180초 검증 완료 |
|---|---:|---:|---:|---:|---:|---:|
| BoN2 | 1,533.42 | 2.000 | 3,142.02 | 73.25% | 103.685 | 48/48 |
| Beam2, 간격 4 | 1,171.40 | 6.979 | 13,847.60 | 90.86% | 279.758 | 26/48 |

Beam은 Generator Token이 더 적었지만 V의 Critique Token이 더 많았다.
두 Arm의 기록 정답 수는 각각 34/48이었다.
Beam의 유효 검증 완료는 47/48건이었다.
Critique 한도에 도달한 요청은 BoN 6/48 및 Beam 24/47건이었다.
분모는 유효 검증을 마친 요청이다.
Beam의 Final p95는 완료한 요청만 반영한다.
V의 평균 노출 경로 비중은 GPU 실행 시간 비율이 아니다.

QPS 0.09의 별도 Beam Arm은 31/48건을 180초에 검증했다.
Final p95는 252.313 s였다.
이 낮은 Offered QPS에서도 해당 배치가 180초 적격 기준에 미달했다.
이 실험은 Search의 추론 품질을 같다고 입증하지 않는다.
별도 GPU 배치 간 우위를 입증하는 대조도 아니다.
검증 정책의 차이가 요구하는 작업량을 기록한 보정이다.

원본: `m2_dev_gen_2g/agg2`.
집계: `review/m2_agg_generative_0121/runs.json`.

## 실제 Scoring 도착의 평균과 Burst

내부 사용자 도착의 20–90% 기간에 기록된 V Worker별 제출을 다시 셌다.
0.50초의 같은 길이 Window를 사용했다.
V 후보 수는 논리 Scoring 입력의 수다.
HTTP 호출 수, GPU 처리 시간 및 미래에 도착할 작업량이 아니다.

| 부하 | 배치 | V Worker 수 | Worker별 평균 후보/s 범위 | Worker별 0.50초 후보 p95 범위 | 0.50초 최대 후보 수 |
|---|---|---:|---:|---:|---:|
| 3GPU, QPS 3.70, N1,024 | Agg DP3 | 3 | 64.66–66.35 | 54.95–57.00 | 86 |
| 3GPU, QPS 3.70, N1,024 | 2PD/1V | 1 | 189.21 | 137.00 | 164 |
| 4GPU, QPS 4.65, N1,024 | Agg DP4 | 4 | 60.13–63.67 | 50.90–53.00 | 86 |
| 4GPU, QPS 4.65, N1,024 | 3PD/1V | 1 | 201.70 | 141.80 | 189 |
| 4GPU, QPS 4.65, N1,024 | 2PD/2V | 2 | 121.01–124.33 | 90.90–92.90 | 122 |
| 8GPU, QPS 6.75, N1,024 | Agg DP8 | 8 | 44.83–50.41 | 40.00–48.00 | 85 |
| 8GPU, QPS 6.75, N1,024 | 5PD/3V | 3 | 124.30–128.34 | 93.00–99.00 | 144 |
| 8GPU, QPS 6.75, N1,024 | 6PD/2V | 2 | 177.57–182.30 | 137.00–138.00 | 241 |

3GPU, 4GPU, 8GPU의 0.50초 Window 수는 각각 402, 323, 201개였다.
같은 Worker 안에서 p95를 평균 후보 수로 나눈 값은 4GPU 2PD/2V에서 1.49–1.50배였다.
같은 값은 8GPU 5PD/3V에서 1.45–1.58배였다.
0.50초 안에서 후보가 균등하게 도착했다고 가정하지 않는다.
예를 들어 4GPU 2PD/2V에서 50 ms의 최대 후보는 68개였다.
두 Worker에서 후보가 없던 50 ms Window의 비율은 35.17–35.97%였다.

한 Worker의 완료가 후속 Search와 다른 Worker의 실제 도착을 바꿀 수 있다.
이 제출 분포는 사용자 요청이 정한 외생 수요가 아니다.
따라서 최종 배치 예측 입력으로 사용하지 않았다.
고정 Burst 대조의 평균 80 및 120후보/s는 이 실측과 규모를 비교할 수 있다.
고정 대조에서 쓴 정확한 동시 도착 패턴이 Live Search에서 그대로 생겼다는 뜻은 아니다.
원본 집계: `review/live_scoring_arrivals_0632/{scoring_arrival_windows.json,scoring_arrival_windows.csv}`.

## Dynamic Branching의 별도 Native 대조

GPU 4–5에서 M1 Semantic Beam과 이전의 Branching Controller를 비교했다.
FastTTS의 공식 구현을 실행한 결과는 아니다.
Offered QPS는 2.05, 실제 도착률은 1.819 req/s였다.
같은 64개 입력과 같은 사용자 Arrival을 사용했다.
Algorithm이 다르면 Trace의 실행 작업은 같지 않다.
정확도 개선 또는 변경하지 않은 Search의 가속으로 보지 않는다.

| 배치 | 검색 | V 후보/제공 요청 | G 생성 Token/제공 요청 | Fanout 4 / Expand 대상 | 유효 검증 | Final p95 (s) |
|---|---|---:|---:|---:|---|---:|
| Agg DP2 | Beam | 54.59 | 1,758.41 | 0/1,716 | 64/64 | 22.280 |
| Agg DP2 | Branching | 55.56 | 1,822.84 | 29/1,718 | 64/64 | 21.682 |
| PD/V | Beam | 54.72 | 1,795.34 | 0/1,720 | 64/64 | 17.554 |
| PD/V | Branching | 55.41 | 1,790.88 | 28/1,714 | 64/64 | 17.065 |

이 Trace에서 Branching은 실제 Fanout 4를 사용했다.
그 빈도는 두 Arm에서 약 1.6–1.7%였다.
가변 Fanout이 항상 높은 V 수요를 만든다고 일반화할 수 없다.
Agg Beam에는 측정 중 Shape JIT가 8건 있었다.
해당 Arm의 시간 수치는 `DIAGNOSTIC`이다.
나머지 세 Arm은 Warm 및 JIT Gate를 통과했다.
정답 수는 표 순서대로 50, 52, 50 및 53/64건이었다.
원시 정답 차이만으로 정책의 품질 비열등성을 선언하지 않는다.
모델 봉인 후 실행한 별도 수요 대조에 한정한다.
공식 Regret에 포함하지 않았다.
원본: `m1_new_branching_transfer_2g`.
집계: `review/new_branching_transfer_0701/runs.json`.
