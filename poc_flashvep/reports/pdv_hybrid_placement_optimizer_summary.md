# Hybrid PDV 배치 선택기

## 구현과 경계

선택기의 입력은 고정한 Generator/Verifier Pair, Search Shape, 도착률, 관측 길이, 물리 GPU 집합 및 SLO다.
Search Shape에는 Width, Fan-out, 최대 Round 및 검증 간격이 있다.
운영자가 예상 입력 길이를 줄 수도 있다.
모델이 다음 단계에서 생성할 Token이나 점수는 입력이 아니다.

T0은 Agg PDV다.
T1은 PD/V, T2는 P/DV, T3는 PV/D다.
T4는 Full PDV다.
각 Template의 Worker 비율을 열거한다.
Tensor Parallel Rank를 별도 물리 GPU로 센다.
TP2 Verifier는 논리 V Worker 1개 및 GPU 2개다.
한 GPU에 복제되는 Generator와 Verifier Weight를 모두 센다.

| 물리 GPU | TP1 Template 조합 수 |
|---:|---:|
| 2 | 4 |
| 3 | 8 |
| 4 | 13 |
| 6 | 26 |
| 8 | 43 |

이 표는 열거 수다.
실행 횟수나 측정된 적격 배치 수가 아니다.
TP를 더 고려하면 후보 수가 달라진다.
Native Worker를 시작해 실제 메모리 적격성을 확인한다.
구조적으로 불가능한 후보는 배치 성능 실패와 분리한다.

## Ranking 및 실측 검증

1. 고정 Model Weight와 명시적 KV Byte로 불가능한 후보부터 제거한다.
2. Search 수요를 예측한다.
3. Native Wave 및 보정에서 얻은 유효 용량을 사용한다.
4. 사전 선언한 후보 Feature에 따라 간섭과 지속 Queue를 추정한다.
5. SLO를 충족할 것으로 예측한 배치에서 완료 Goodput을 비교한다.
6. 예측 Goodput이 2% 안이면 더 짧은 예측 Final p95를 우선한다.
7. 제안 및 TriInfer-style 대조에 같은 짧은 Replay 상한을 사용한다.
8. 선택, 비교 Arm, GPU 집합 및 실행 소스 SHA-256을 사전에 봉인한다.
9. Native vLLM에서 같은 Offered 요청으로 실제 실행한다.

메모리 Prune과 모델 Risk Prune을 구분한다.
소규모 Wave 추정만으로 안정 불가능을 단정하지 않는다.
이전 긴 부하와 사전 Deadline 예측이 모두 강한 위험을 지지할 때만 모델 Prune 후보가 된다.
실측 적격 배치를 제거한 경우를 따로 센다.
후보가 불가능함과 관측이 부족함은 다른 상태다.

최고 Native 배치는 실제 실행한 후보 안에서만 고른다.
이를 Restricted Empirical Best로 기록한다.
적격 후보가 없는 셀에는 Regret이 없다.
유효한 Finite 배치가 지속 안정하다는 뜻도 아니다.
지속 Regret은 관측한 안정 배치와 별도로 비교한다.

## 증거 상태

구성 생성과 Native 표준 및 TP Preflight를 CPU에서 확인했다.
Verifier/Generator 모델 실행을 다시 구현하지 않았다.
현재 구현 확인은 최종 온라인 효과의 근거가 아니다.

## 2GPU의 Native 설정 탐색

M1의 네 배치에 같은 세 설정을 적용했다.
설정은 공통 설정, V의 KV 여유 확대, Generator Chunk 축소다.
각 설정의 보정은 Beam4 및 BoN4에서 각각 48건이다.
한 배치가 유리해질 때까지 설정을 바꾸지 않았다.
측정 중 Shape JIT가 있는 설정은 선택에서 제외했다.
원시 정확도가 공통 설정보다 5%p 넘게 하락한 경우도 제외했다.

| M1 배치 | 두 Search의 보정 기준으로 선택한 설정 |
|---|---|
| Agg DP2 | V KV 여유 확대 |
| PD/V | 공통 설정 |
| P/DV | V KV 여유 확대 |
| PV/D | 공통 설정 |

설정 선택은 최종 응답의 성능을 읽기 전에 고정한다.
M1 Beam4의 공통 설정과 튜닝 설정은 같은 QPS 2.00 및 같은 요청 Trace에서도 비교한다.
두 비교는 동일 GPU 0–1에서 실행한다.
설정 변경의 효과를 배치만 바꾼 효과로 쓰지 않는다.
원본 집계는 `review/m1_tune_first/{runs.json,tuning.json}`이다.

M3에서도 네 배치에 같은 세 설정을 적용했다.
GPU 2–3의 Native 보정 Arm 24개를 모았다.
보정 부하는 Beam4 QPS 2.40 및 BoN4 QPS 1.20이다.
각 Arm의 Offered는 48건이다.

| M3 배치 | 선택한 설정 | 명시적 G/V KV | V Sequence 제한 |
|---|---|---:|---:|
| Agg DP2 | 공통 | 12 / 8 GiB | 48 |
| PD/V | 공통 | 12 / 8 GiB | 48 |
| P/DV | V KV 여유 확대 | 10 / 10 GiB | 64 |
| PV/D | V KV 여유 확대 | 10 / 10 GiB | 64 |

표의 KV는 Worker별 구성이다.
배치의 전체 물리 KV 용량은 Replica 수에 따라 달라진다.
Agg에서 V KV 확대와 Chunk 축소는 원시 정확도 보류선에 걸렸다.
48건 보정은 품질 비열등성 검정이 아니다.
M1와 M3가 같은 구조를 써도 모든 Native 설정 선택이 같지는 않았다.
새 설정은 최종 성능을 볼 때 다시 조정하지 않는다.
원본은 `m3_tune_2g`다.
선택 Receipt는 `review/m3_runtime_settings_2123.json`이다.

## Warm-up의 도착 모양 대조

M1의 4GPU BoN4에서 Warm-up을 32건에서 일괄 64건으로 늘렸다.
64건을 한꺼번에 낸 뒤에도 세 배치에서 측정 중 JIT가 발생했다.
따라서 Warm-up 건수만 늘리지 않았다.
같은 64개 Warm-up 문제를 두 차례 8건 Wave와 48건 Open-loop 부하로 나눴다.
Open-loop는 측정의 Offered QPS 3.00을 사용했다.
Warm-up에 별도 도착 Seed를 사용했다.
실측 64건의 Arrival Trace는 모든 대조에서 같았다.

| 배치 | 일괄 32건 이후 JIT | 일괄 64건 이후 JIT | 혼합 64건 이후 JIT |
|---|---:|---:|---:|
| Agg DP4 | 6 | 9 | 0 |
| 3PD/1V | 6 | 8 | 0 |
| 2P/1D/1V | 1 | 1 | 0 |

혼합 Warm-up을 쓴 세 배치는 각각 64/64건의 유효 검증을 완료했다.
이는 Native 시작 한 번씩의 대조다.
JIT 제거를 배치의 신규 최적화 또는 재현된 성능 향상으로 보지 않는다.
이 결과를 보고 최종 BoN 및 BoN 혼합의 Warm-up 계약을 봉인 전에 고정했다.
같은 셀의 제안 배치, 기준선 및 짧은 Replay에 같은 준비 규칙을 사용한다.
측정 구간 또는 정답을 Warm-up에 사용하지 않는다.
측정 중 남는 JIT는 이전과 같은 자격 기준으로 검사한다.

원본은 `m1_cal_screen_4g`, `m1_cal_warm_bon_4g` 및 `m1_cal_warm_shape_4g`다.
혼합 대조의 집계는 `review/warmshape_complete_2159/runs.json`이다.

M3의 GPU 4–7에서 일괄 64건의 BoN4 Warm-up을 별도로 확인했다.
다섯 배치에 QPS 2.40의 같은 64개 측정 요청을 사용했다.
모든 배치에서 64/64건을 유효하게 검증했다.
Agg DP4에서만 측정 중 JIT가 8건 발생했다.
나머지 네 배치에서는 JIT가 발생하지 않았다.
이 Agg 레코드를 적격 배치 성능이나 Fit에 사용하지 않는다.
M3 실측의 최종 Warm-up 통과 여부는 각 별도 실행에서 다시 확인한다.
원본은 `m3_cal_warm_bon_4g`다.
집계는 `review/m3_cal_warm_bon_2330/runs.json`이다.

## 정식 Core 모델의 봉인

2026-12-07 01:08 KST에 Core 모델을 고정했다.
집계한 Native 레코드 455개에는 최종 Hold-out과 Match Replay가 없다.
보정 295개, 개발 83개, 별도 대조 77개로 나눴다.
개발 20셀 중 16셀에 측정 적격 배치가 있었다.

A0는 등록한 A계열 절차에서 최종 선택됐다.
개발에서 A0는 적격 16셀 중 3개를 놓쳤다.
부적격 선택은 20셀 중 7개였다.
Median Regret은 2.40%, p95 Regret은 100.00%였다.
동일 입력의 B7은 3/16개를 놓쳤고 부적격 6/20개를 선택했다.
보조 용량 가드는 이 개발 집합에서 B7과 같은 결정을 했다.
이 시점의 증거는 새로운 비용 모델의 우위를 지지하지 않는다.

고정 Bundle SHA-256:
`2f93fe6aaf1e334d0d82956009b52447522432d3b5a1ee571e933f323aac8e49`.
원본은 `review/auto_core_solver/solver_receipt.json`이다.
독립 Native Replay와 Held-out의 실행 명령은 이 SHA를 참조한다.

## 큰 GPU 예산 및 Verifier를 위한 Broad 봉인

2026-12-07 05:43 KST에 Broad Bundle을 고정했다.
선택된 모델 가족은 Core와 같은 A0다.
보정 321개, 개발 106개 및 별도 대조 80개를 사용했다.
독립 Held-out과 최종 Native Replay는 배포 적합에 사용하지 않았다.
새 6/8GPU 보정과 M4의 뒤쪽 개발 실측을 추가했다.

개발 28셀 중 20셀에 측정한 적격 배치가 있었다.
A0는 적격 4/20개를 놓쳤고 부적격 배치를 10/28셀에서 선택했다.
A0의 Median Regret은 2.84%였다.
A6은 적격 2/20개를 놓쳤고 부적격 배치를 5/28셀에서 선택했다.
A6의 Median Regret은 1.87%였다.
두 모델의 p95 Regret은 100%였다.
B7의 Median Regret은 0.00%였다.
B7은 적격 3/20개를 놓쳤고 부적격 배치를 10/28셀에서 선택했다.
이 수치는 개발 대조다.
위 결과로 모델 가족을 다시 선택하지 않았다.

Broad Bundle SHA-256:
`30acf5758d1501d00266cd58b22eafd5d88ee4a390e6fd5ece569d0e238dd4ea`.
Broad의 M1 6/8GPU, M4 2GPU, M5 4GPU는 같은 Bundle로 봉인했다.
이 셀에서 B6는 별도 Match Replay를 수행하지 않는다.
보정 Short Trace를 사용하는 Adaptation이다.
Core의 실제 Matched Native Replay 비교와 분리한다.

## CPU 배치 결정 시간

현재 고정한 Bundle을 읽은 뒤 실제 선택 코드를 반복했다.
CPU 95 한 개로 고정했다.
각 조건에서 첫 호출을 별도로 기록했다.
이후 호출 6회의 중앙값이 아래 표다.
각 호출은 A0 또는 A1을 하나만 계산했다.
Native 배치를 시작하지 않는 `MEASURED_CPU_MICROBENCHMARK`다.

| Pair | GPU 수 | 전체 열거 | Protocol 비교 범위 | A0 중앙 시간 (ms) | A1 중앙 시간 (ms) |
|---|---:|---:|---:|---:|---:|
| M1 | 2 | 4 | 4 | 6.46 | 6.50 |
| M1 | 3 | 8 | 8 | 11.30 | 11.38 |
| M1 | 4 | 13 | 13 | 18.40 | 18.30 |
| M1 | 6 | 26 | 26 | 37.72 | 38.12 |
| M1 | 8 | 43 | 43 | 66.99 | 67.76 |
| M4 | 2 | 4 | 3 | 2.81 | 2.83 |
| M5 | 4 | 39 | 5 | 4.19 | 4.23 |

CPU 시간에는 후보 열거, 구조 및 메모리 검사와 기준선 Ranking이 포함됐다.
Python 시작, GPU Profiling, 모델 적합, Native Replay 및 배포 시작은 제외했다.
M5에서 39개 중 5개를 평가한 것은 사전 Protocol의 TP 범위 제한이다.
나머지 34개를 메모리 부족으로 판정한 것이 아니다.
사용자 배포의 전체 선택 비용은 이 CPU 숫자만으로 설명하지 않는다.
집계: `review/decision_overhead_repro_0728.json`.
재현: `decision_overhead.py`.

## 최종 동일 Replay 예산

Core에서 두 K=3 정책이 각각 요청한 후보를 모두 적격으로 회수한 구간은 13개 실제 시작이다.
이 구간은 9개 고유 Replay Protocol과 12개 적격 최종 시작을 포함한다.
각 정책의 39개 참조를 고유 Arm 27개로 환산했다.
실제 Arm 예약 합은 A0 4.026 GPU-hours 및 B6 4.041 GPU-hours였다.
같은 참조를 전체 물리 예약에서 두 번 청구하지 않았다.

두 선택기의 Median Regret은 0.043%, p95는 52.00%, Worst는 100%였다.
부적격 선택은 두 선택기에서 각각 2/13개였다.
짧은 보정이 적격이어도 최종 장기 Trace가 부적격일 수 있었다.
같은 예산의 기준선보다 더 높은 선택 품질을 확인하지 못했다.
A0 K=3은 4GPU M1에서 가장 높은 적격 완료 Goodput의 배치를 골랐다.
같은 부하의 고정 Hybrid도 같은 배치였다.
M3 4GPU 검증 간격 2에서는 B6가 더 좋은 배치를 골랐다.

전체 GPU 연구 예약은 139.481 GPU-hours였다.
이 수치는 116개 실제 예약의 합이다. Kernel Active Time과 Burner는 포함하지 않는다.
출처: `review/final_core/r3/evaluation.json`, `review/final_budget/budget.json`.
