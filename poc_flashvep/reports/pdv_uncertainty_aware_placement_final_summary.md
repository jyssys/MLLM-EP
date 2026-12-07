# PDV Method II: 공동 Search 수요 예측과 위험 기반 배치 Profile

> 연구 장부 초안. 관측이 끝난 Family만 판정한다. 진행 중인 검증을 최종 Method 결과로 세지 않는다.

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

M3 Omni-MATH의 새 Final 세 번에서 D6의 D 출력 오차는 −2.62%∼−1.71%였다.
V 입력 오차는 −1.82%∼−1.45%였다.
A1의 같은 오차는 각각 −42.21%∼−41.67% 및 −27.69%∼−27.42%였다.
예측 정확도는 개선됐다.
그러나 고정한 유료 Profile은 1,378.892 GPU-s를 썼고 첫 순위 Agg를 직접 시험하지 않았다.
선택한 PD/V의 Regret은 세 번 모두 100%였다.
세 번 모두 Agg만 적격이었다.
B6와 일반 Queue는 Agg를 선택했다.
[Scouting과 실제 선택](pdv_uncertainty_aware_scouting_summary.md).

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

## 잠근 Native 평가: M1 2GPU

M1 Qwen3-8B와 PRM-7B, 물리 GPU 6–7, 3.05 req/s, Beam 4 간격 1의 512건이다.
각 시작에서 같은 고유 문제 256개를 사용했다.
독립 시작은 세 번이다.
네 배치와 세 시작의 12개 Arm이 모두 Warm/JIT 관문을 통과했다.

| 시작 | Agg DP2 p95 | PD/V p95 | Agg 30초 검증 / 512 | PD/V 30초 검증 / 512 |
|---:|---:|---:|---:|---:|
| 1 | 45.458초 | 33.671초 | 391 | 473 |
| 2 | 47.303초 | 33.620초 | 406 | 472 |
| 3 | 46.804초 | 30.827초 | 402 | 481 |

PD/V는 세 시작의 유일한 30초 유한 코호트 적격 배치였다.
관측한 지속 부하에서는 적격 배치가 없었다.
PD/V의 p95 감소 중앙값은 28.93%다.
시작 단위 평균 비율의 Bootstrap 95% CI는 [0.659, 0.741]이다.
30초 완료 Goodput은 공통 분모 기준 19.65%, 정답 Verified Goodput은 11.37% 높았다.
문제 단위 paired 정확도 차이는 +0.26%p [95% CI −0.78, +1.37]%p였다.
−3%p 기준을 통과했다.
엄격한 내부 Decode 목표 95%를 통과한 배치는 없었다.

고정 B1, TriInfer-style, 균등 경험 Profile과 Fixed Long이 모두 PD/V를 골랐다.
일반 첫 후보 확인 정책도 PD/V를 골랐다.
일반 및 V 위험의 첫 후보 확인은 실제로 372.72 및 366.64 GPU-s를 예약했다.
같은 선택의 Fixed Long은 661.85 GPU-s를 예약했다.
일반 첫 후보 확인이 43.68% 적게 예약했지만, 이 수치의 단위는 각 정책의 한 Profile이다.
위의 배치 성능 차이는 선택기의 고유 이득이 아니다.
V 위험 신호가 일반 첫 후보 확인보다 더 좋은 배치를 골랐다는 근거도 없다.

## 잠근 Native 평가: M1 4GPU의 Runtime 확인

4.65 req/s, Beam4 간격 1 및 N1,024에서 2PD/2V와 Agg DP4를 비교했다.
원래 세 시작에서 2PD/2V는 30초 내에 매번 1,024/1,024개를 검증했다.
Agg의 두 시작은 측정 중 Sampler JIT로 결격이었다.
양쪽이 측정 자격을 갖춘 첫 시작의 p95 감소는 36.25%였다.

같은 문제의 새 서버 시작 세 번에 공통 Sampler 시작 호출을 적용했다.
여섯 Arm 모두 Warm/JIT 관문을 통과했다.
2PD/2V의 p95는 중앙값 기준 39.00% 짧았다.
시작 단위 평균 비율의 Bootstrap 95% CI는 [0.604, 0.624]였다.
공통 30초 완료 Goodput은 8.82%, 정답 Verified Goodput은 1.68% 높았다.
세 시작의 2PD/2V는 모두 30초 내 1,024/1,024개를 검증했다.
256개 고유 문제의 paired 정확도 차이는 +0.13%p [95% CI −0.78, +1.07]%p였다.
−3%p 비열등성을 통과했다.
95% 내부 Decode 기준은 충족하지 못했다.

이 확인은 고정 2PD/2V의 배치 효과를 반복한 결과다.
B1과 B7도 같은 배치를 골랐다.
새 Sampler 대조를 원래 독립 문제 평가나 새 선택기의 이득으로 사용하지 않는다.
[잠근 Native 평가](pdv_uncertainty_aware_heldout_online_summary.md).

## 별도 검증 및 Hidden Demand

M3 Omni-MATH 간격 4의 첫 Agg Arm은 측정 중 Sampler JIT 때문에 비교 자격이 없었다.
새 고유 문제 128개와 공통 Sampler Warm으로 응답 512개를 다시 관측했다.
GPU 4–5의 Agg, PD/V, PV/D 세 Arm에서 60초 내 검증은 모두 512/512였다.
p95는 각각 32.594초, 33.475초, 32.186초였다.
새 대조의 PV/D는 Agg보다 1.25% 빨랐다.
이전 JIT가 만든 Regret 차이를 검증 수요 예측 이득으로 해석하지 않는다.

기존 Beam8 대조에서 D가 막힌 배치는 V에 후속 후보를 늦게 제출했다.
그 경우 작은 V Queue만으로 V 용량의 적절성을 판단할 수 없다.
기존 장기 자료의 N32에서 준비 상태에 예상 제출량 차이를 더했다.
87개 실제 마감 실패 중 오적격은 28개에서 13개로 줄었다.
사용자 Queue만 사용한 대조의 오적격은 15개였다.
별도로 반복 경로를 더했을 때 오적격은 18개였다.
이 수치는 새 네이티브 선택 결과가 아니다.
같은 배치에서 Native D Sequence 한도만 낮췄다.
2GPU PV/D의 64–128 Arrival 구간 V 제출은 초당 121.905개에서 43.509개로 줄었다.
전체 검증 후보 수는 양쪽 모두 요청당 62.992개였다.
3GPU에서 D와 V를 물리적으로 분리해도 같은 방향을 관측했다.
V 한도만 낮춘 별도 대조에서는 반대 방향을 입증하지 못했다.

동일한 1,470 GPU-s 상한의 Native Profile 셋을 수행했다.
세 Hidden 대조는 모두 PD/V를 골랐다.
새 위험 신호가 관측 연장을 바꾼 시점은 없었다.
별도 192개 문제의 N512 두 시작에서도 PD/V가 유일한 적격이었다.
PD/V는 Agg보다 p95를 42.35% 및 44.91% 줄였다.
고정 Hybrid, 일반 Queue 및 TriInfer-style도 같은 PD/V를 골랐다.
따라서 새 Hidden 신호의 선택 이득으로 세지 않는다.
[Hidden Demand 대조](pdv_hidden_verification_demand_summary.md).

## 재현 경계

최적 배치는 실제 측정한 등록 후보의 Restricted Best다.
공통 Deadline 분모의 완료 Goodput과 Drain 포함 등록 Goodput을 나눈다.
물리 예약 시간, Host V RPC 및 시계열 토큰 수를 GPU Kernel Active Time으로 표시하지 않는다.
품질은 고유 문제 단위의 paired 정확도 차이다.
Profile 예산에는 Weight Loading, Warm-up, 실패, Drain 및 사용한 유료 Scout를 포함한다.
독립 최종 비교 비용은 Profile 비용과 분리한다.

[Spec](pdv_uncertainty_aware_placement_poc_spec.md), [실패 분류](pdv_previous_method_failure_taxonomy_summary.md), [Oracle](pdv_demand_capacity_oracle_decomposition_summary.md), [공동 수요](pdv_joint_search_demand_prediction_summary.md), [Scouting](pdv_uncertainty_aware_scouting_summary.md), [같은 예산](pdv_matched_profiling_budget_summary.md).
