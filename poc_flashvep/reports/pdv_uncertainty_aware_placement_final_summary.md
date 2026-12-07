# PDV Method II: 공동 Search 수요 예측과 위험 기반 배치 Profile

> 연구 장부 초안. 아래 Native 표는 잠근 M1 첫 시작에 한정된다. 반복 평가와 나머지 Family는 완료 후 별도로 판정한다.

## 연구 질문과 기존 근거

같은 GPU 예산에서 더 좋은 배치를 고르거나, 같은 배치를 더 적은 새 측정 비용으로 확인할 수 있는지 검증한다.
새 Search나 Verifier를 개발하지 않았다.
이전 연구의 2PD/2V는 M1 4GPU 장기 부하에서 Agg DP4보다 p95가 37.9% 짧았다.
30초 완료 Goodput은 10.6%, 정답 Verified Goodput은 2.7% 높았다.
고정 Hybrid B1과 B7도 같은 배치를 골랐다.
기존 배치의 이득은 새 선택기의 이득이 아니다.
[이전 Capacity-aware 결과](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_capacity_aware_placement_final_summary.md).

Motivation 우선 작업을 끝낸 뒤 Method를 같은 분할에서 재개했다.
Motivation의 40–60% Host 사례는 실제 실행의 설명용 근거다.
그 사례는 강한 Scoring PRM에 대한 품질 관문을 통과한 Method Hold-out이 아니다.
별도로 Scoring Beam8에서 32–33%의 물리 V 수요를 계측했다.
Motivation 자료는 새 Method의 최종 선택 입력에 넣지 않았다.
[우선 Motivation 결과](https://github.com/jyssys/MLLM-EP/blob/eab0177dac9c34272d35fcb0241195993d87125d/poc_flashvep/reports/pdv_realistic_intermediate_verification_workload_final_summary.md).

## 이전 실패의 분해

기존 집계와 Native 추적 639개의 지문을 대조했다.
같은 문제, 도착선 및 시작의 Arm을 서로 독립인 요청으로 세지 않았다.
같은 Replay K=3의 이전 최종 13개 시작에서 A0와 B6의 p95 Regret은 모두 52.0%였다.
최악은 100%였다. 양쪽 모두 적격을 한 번 놓쳤다.
중앙값 0.043%로는 이 실패를 설명할 수 없다.

기존 Core의 적격 시작 20개의 Level 2에서 정확한 후보 수 O1은 p95 Regret 19.58%를 낮추지 못했다.
실제 D 출력과 V 입력을 넣은 O2의 p95는 6.97%였다.
이는 이미 관측한 이전 A1의 p95와 같다.
관측 운영률을 Capacity처럼 넣은 O3의 p95는 100%였다.
운영률은 진정한 지속 가능 Capacity가 아니다.
O2, O3와 장기 Queue O4를 합쳤을 때 p95는 6.06%였다.
이 비교는 `OFFLINE_ORACLE`이다. 미래 정보를 쓰는 실제 배치 선택기로 해석하지 않는다.

이전 AIME 2026의 후보 예측은 실제와 1.21% 차이였다.
생성 길이는 48.56%, V 입력은 41.01% 과소예측했다.
정확한 후보 수가 올바른 총 서비스 수요를 보장하지 않는다.
다른 실패는 같은 부하에서 Profile 창이 끝나기 전에 누적 Queue가 드러나지 않아 발생했다.
수요와 실제 처리 용량의 오차를 별도로 본 이유다.

## A. Joint Demand와 Scouting

D3는 생존 Branch의 누적 경로로 Round별 V 문맥을 추정한다.
D4는 해당 V 문맥과 D 출력의 예측을 결합한다.
Branch가 폐기되기 전에 생성한 D 작업과 V로 제출한 문맥을 분리한다.
토큰 수는 물리 GPU 서비스 시간으로 환산하지 않는다.
불확실성에서는 같은 보정 잔차 벡터의 D/V 상관관계를 유지한다.

신규 개발 6개 셀에서 이전 A1의 D 출력, V 후보, V 입력 MAPE는 49.07%, 22.77%, 39.08%였다.
D4는 34.08%, 22.77%, 28.01%였다.
기본 D0는 D 출력에서 14.93%로 더 낮았다.
같은 코호트와 겹치지 않는 전체 Search 32개로 보정한 D6은 8.92%, 4.74%, 8.50%였다.
이 수치는 개발 예측이다. 배치 효과나 최종 일반화가 아니다.
10–90% 경험 구간은 각각 3/6, 2/6, 3/6개를 덮었다.
분포 밖 Coverage를 보장하지 못했다.

별도 M3 Omni-MATH에서는 초기 두 Round의 N8 및 N16 Scout가 D 출력의 과소예측을 약 30% 남겼다.
독립 Cold 전체 N32 Scout는 32/32개가 유효했다.
비용은 683.568 GPU-s다.
이 비용은 Scout 사용 정책의 1,860 GPU-s 총 상한에 포함했다.
내부 데이터의 길이 보정과 유료 Profile 뒤의 Placement 선택을 별도로 평가한다.

## B. Adaptive Profiling과 C. Burst

짧은 Probe 뒤 Drain을 하고 새 서버를 켜는 측정은 계속된 Search가 아니다.
같은 Open-loop 실행에서 여러 시점의 마감 완료, 사용자 미완료 요청, D/V RPC를 기록했다.
마감이 아직 지나지 않은 요청을 성공으로 계산하지 않았다.
처리 시간이 짧다는 이유만으로 지속 부하가 안정적이라고 판단하지 않았다.

이전 184개 장기 Trace의 오프라인 재구성에서 일반 마감 규칙의 잘못된 조기 승인은 10개였다.
전체 사용자 Queue를 추가한 규칙은 2개였다.
V Queue 및 Burst를 더한 규칙의 종료 행동은 전체 Queue 규칙과 같았다.
이는 Profile을 바꾼 Native 결과가 아니다.
신규 4GPU 개발 3PD/1V의 같은 실행에서 N256의 116/117개 유효 마감은 N512의 202/373개로 줄었다.
그때 미완료 V RPC는 75에서 168개로 늘었다.
사용자 Queue와 V 규칙 모두 이 Probe를 연장했다.

고정 입력을 사용한 기존 Native Replay에서 계획 평균 120 candidates/s의 일정 도착은 Group p95 73.79–83.29ms였다.
0.5초 Burst의 p95는 408.23–412.12ms였다.
같은 모델 및 후보를 썼다.
이 결과를 Live Search의 배치 Gain으로 사용하지 않는다.

## 첫 번째 잠근 Native 시작

M1 Qwen3-8B와 PRM-7B, 물리 GPU 6–7, 3.05 req/s, Beam 4 간격 1의 512건이다.
고유 문제는 256개다.
네 Arm 모두 Worker Warm-up 및 측정 중 JIT Gate를 통과했다.

| 배치 | 30초 내 검증 / 512 | Final p95 | 정답 / 512 | 관측 안정성 |
|---|---:|---:|---:|---|
| Agg DP2 | 391 | 45.458초 | 390 | CAPACITY_UNCERTAIN |
| PD/V | 473 | 33.671초 | 388 | UNSTABLE_OBSERVED |
| PV/D | 89 | 85.916초 | 385 | UNSTABLE_OBSERVED |
| P/DV | 26 | 196.094초 | 377 | UNSTABLE_OBSERVED |

PD/V는 유일한 30초 유한 코호트 적격 배치였다.
지속 부하 적격 배치는 없었다.
PD/V와 Agg의 p95 차이는 −25.93%였다.
PD/V의 paired 정확도 차이는 −0.39%p [95% CI −1.95, +1.17]%p다.
같은 검증 정책의 비교에서 −3%p 기준을 통과했다.
엄격한 Decode 목표 95%를 통과한 배치는 없었다.

고정 B1, TriInfer-style, 균등 경험 Profile과 Fixed Long이 모두 PD/V를 골랐다.
일반 첫 후보 확인 정책도 PD/V를 골랐다.
일반 및 V 위험의 첫 후보 확인은 실제로 372.72 및 366.64 GPU-s를 예약했다.
같은 선택의 Fixed Long은 661.85 GPU-s를 예약했다.
일반 첫 후보 확인이 43.68% 적게 예약했지만, 이 수치의 단위는 각 정책의 한 Profile이다.
위의 배치 성능 차이는 선택기의 고유 이득이 아니다.
V 위험 신호가 일반 첫 후보 확인보다 더 좋은 배치를 골랐다는 근거도 없다.

## 재현 경계

최적 배치는 실제 측정한 등록 후보의 Restricted Best다.
공통 Deadline 분모의 완료 Goodput과 Drain 포함 등록 Goodput을 나눈다.
물리 예약 시간, Host V RPC 및 시계열 토큰 수를 GPU Kernel Active Time으로 표시하지 않는다.
품질은 고유 문제 단위의 paired 정확도 차이다.
Profile 예산에는 Weight Loading, Warm-up, 실패, Drain 및 사용한 유료 Scout를 포함한다.
독립 최종 비교 비용은 Profile 비용과 분리한다.

[Spec](pdv_uncertainty_aware_placement_poc_spec.md), [실패 분류](pdv_previous_method_failure_taxonomy_summary.md), [Oracle](pdv_demand_capacity_oracle_decomposition_summary.md), [공동 수요](pdv_joint_search_demand_prediction_summary.md), [Scouting](pdv_uncertainty_aware_scouting_summary.md), [같은 예산](pdv_matched_profiling_budget_summary.md).
