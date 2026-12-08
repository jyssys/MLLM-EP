# PDV Method II: 공동 Search 수요 예측과 위험 기반 배치 Profile

## 핵심 판정

같은 GPU 수에서 검증의 배치를 조정할 가치는 재현됐다.
그러나 새로운 Verification-specific 선택기의 독립적인 우위는 입증하지 못했다.
가장 강한 새 배치 실측은 M1 4GPU의 공통 Sampler 확인이다.
세 독립 시작에서 고정 2PD/2V의 Final p95는 Agg DP4보다 중앙값 기준 39.00% 짧았다.
일반 기준선이 같은 배치를 골랐다. 이 결과를 선택기의 이득으로 세지 않는다.

| 항목 | 판정 | 근거 |
|---|---|---|
| 같은 GPU 예산의 고정 Hybrid | `GO_PHENOMENON_ONLY` | M1 2/4GPU에서 지연과 Reasoning Goodput 이득을 재현했다. 엄격한 Interactive 기준은 충족하지 못했다. |
| A: Joint Demand 예측 | `CONDITIONAL_GO` | D 및 V 입력에 대한 추정값으로 유용하다. 실제 배치 선택의 추가 이득은 입증하지 못했다. |
| A: 유료 Scout와 통합한 선택 | `NO_GO_INCREMENTAL` | M3의 수요 오차를 줄였지만 시험한 후보 정책이 세 시작의 유일한 적격을 놓쳤다. |
| B: 일반 Queue 기반 첫 후보 확인 | `CONDITIONAL_GO` | M1의 일부 조건에서 같은 배치를 더 적은 Cold Profile 비용으로 확인했다. 고정 배치의 0 추가 비용보다 싸다는 뜻은 아니다. |
| C: Burst 추가 신호 | `NO_GO_INCREMENTAL` | Fixed Replay의 Tail 변화는 관측했다. Live Profile의 추가 정지 또는 연장 행동과 적격 선택 이득을 입증하지 못했다. |
| Hidden Demand 현상 | `GO_PHENOMENON_ONLY` | D 용량을 낮추면 V에 실제로 제출되는 작업이 줄었다. 전체 검증 후보는 줄지 않았다. |
| Hidden Demand-aware 선택 | `NO_GO_INCREMENTAL` | 독립 Native 확인에서 일반 Queue와 다른 적격 선택을 하지 않았다. 기본 정책으로 채택하지 않았다. |
| A+B 또는 A+B+C의 신규 Method | `NO_GO_INCREMENTAL` | 비교한 강한 일반 정책과 고정 배치 대비 Verification-specific 신호의 반복 가능한 추가 이득을 확보하지 못했다. |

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
이 전환에서 미예약 작업 17개를 같은 조건으로 새 Scope에 등록했다.
완료한 Profile을 다시 측정하지 않았다.
Method 파티션 12개와 Motivation Manifest 32개의 정규화한 문제 지문에 교집합은 없었다.
[복귀 기록](../pdv_uncertainty_aware_placement/CHECKPOINT.md).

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
3GPU Beam 및 혼합 부하의 두 Native Burst Profile을 추가했다.
두 Profile에 남은 22개 관측 시점에서 Burst 추가 신호는 일반 Queue 대조의 정지 또는 연장 동작을 바꾸지 않았다.
이는 같은 시점에 규칙을 다시 적용한 Ablation이다.
해당 결과를 22개의 독립 서버 시작으로 세지 않는다.
Burst를 기본 선택기에 추가할 근거는 확보하지 못했다.

일반 사용자 Queue, V Queue 추가, Burst 추가 정책은 같은 D4 초기 순위를 사용했다.
따라서 이 대조는 D4 예측을 고정한 뒤 관측 신호를 바꾼 비교다.
A1 순위에 같은 V 관측 규칙을 쓴 정책도 두 2GPU Family에서 검증했다.
해당 여섯 시작에서 A1 및 D4 순위의 실제 Profile은 같은 적격 배치를 골랐다.
과거 경험 순위만 사용한 일반 첫 후보 확인은 별도 기준선이다.
이 기준선에 Joint Demand의 학습 이득을 귀속하지 않는다.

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
2PD/2V의 내부 Decode 통과율 범위는 26.56–31.93%였다.
Agg의 범위는 0–0.20%였다.
측정 및 Drain 구간의 완료당 GPU-s는 2PD/2V가 0.905–0.919, Agg가 0.924–0.929였다.
이 GPU-s에는 서버 시작 비용이 없다. GPU Kernel Active Time도 아니다.

이 확인은 고정 2PD/2V의 배치 효과를 반복한 결과다.
B1과 B7도 같은 배치를 골랐다.
새 Sampler 대조를 원래 독립 문제 평가나 새 선택기의 이득으로 사용하지 않는다.
[잠근 Native 평가](pdv_uncertainty_aware_heldout_online_summary.md).

## 3GPU의 지속 부하와 6/8GPU 확장

3GPU의 4.10 req/s Beam4를 N1,024로 세 번 실행했다.
등록한 네 배치 중 30초 마감 적격은 세 시작 모두 없었다.
Agg만 관측한 부하 창에서 안정적이었다.
Agg는 30초 안에 865–885/1,024개를 검증했다.
60초 안에는 세 시작 모두 1,024/1,024개를 검증했다.
이 마감 민감도가 등록한 30초 판정을 바꾸지는 않는다.
1PD/2V에서는 N128 시점에 마감이 지난 6개가 모두 제때 끝났다.
같은 시점에 미완료 D RPC는 215–236개였다.
짧은 창의 완료율과 V Queue만으로는 위험을 확인할 수 없었다.
서비스 전체 또는 D의 미완료 작업은 이미 위험을 나타냈다.

6GPU의 5.75 req/s Beam4를 N1,024로 한 번 실행했다.
일반 Queue, V 추가 Queue 및 과거 보정 B7은 4PD/2V를 골랐다.
B6는 Full 2P/2D/2V를 골랐다.
4PD/2V의 p95는 Agg보다 33.67%, B6의 Full보다 17.08% 짧았다.
세 배치의 p95는 각각 18.396초, 27.732초, 22.185초였다.
4PD/2V의 30초 정답 Goodput은 Agg보다 1.40% 낮았다.
가장 강한 고정 Hybrid 3PD/3V에 대한 p95 감소는 0.69%였다.
이 대조의 paired 정확도 차이는 −1.66%p [95% CI −3.12, −0.29]%p였다.
고정 Hybrid에 대한 −3%p 비열등성은 입증하지 못했다.
새 Verification 신호는 일반 Queue나 B7과 다른 배치를 고르지 않았다.

8GPU의 7.25 req/s Beam4를 N1,024로 한 번 실행했다.
네 배치 모두 Warm/JIT 관문을 통과했다.
일반 Queue와 V 추가 Queue는 4PD/4V를 골랐다.
4PD/4V의 Final p95는 18.965초였다.
Agg 27.366초, 고정 6PD/2V 32.240초, B6의 Full 19.993초보다 각각 30.70%, 41.17%, 5.14% 짧았다.
4PD/4V와 Full은 30초 안에 모두 1,024/1,024개를 검증했다.
두 배치의 30초 완료 Goodput과 Regret은 같았다.
4PD/4V의 고정 Hybrid 대비 정답 Goodput은 3.05% 높았고, Full 대비 0.38% 낮았다.
4PD/4V의 paired 정확도는 256개 고유 문제에서 두 대조의 −3%p 기준을 통과했다.
고정 6PD/2V의 관측 V 미완료 RPC는 65 → 102 → 131개로 늘었다.
같은 창에서 이 배치는 지속 부하 관문을 통과하지 못했다.
4PD/4V는 일반 Queue도 고른 배치다.
한 시작의 크기 확장 결과다. 다른 QPS로 측정한 작은 GPU 예산과 직접 비교해 Scaling Speedup을 계산하지 않는다.

## 3GPU 혼합 부하

3.85 req/s의 Burst 도착선에서 Beam4 384건과 BoN4 128건을 실행했다.
네 배치 모두 Warm/JIT 자격을 얻었다. 독립 시작은 한 번이다.
고정 2PD/1V의 p95는 23.587초로 Agg의 30.447초보다 22.53% 짧았다.
30초 검증은 각각 511/512개 및 483/512개였다.
공통 완료 Goodput은 5.80%, 정답 Verified Goodput은 2.62% 높았다.
256개 고유 문제에서 paired 정확도 차이는 +1.17%p [95% CI −1.17, +3.71]%p였다.
두 배치 모두 지속 부하 판정은 `CAPACITY_UNCERTAIN`이었다.
이를 지속 가능 최대 부하의 승리로 해석하지 않는다.

B6, 일반 Queue, V 추가, Burst 추가 및 고정 Hybrid도 2PD/1V를 골랐다.
원래 Halving은 Agg를 골라 Regret 5.48%를 기록했다.
미리 등록한 마지막 관측 기준의 Halving은 같은 2,303.258 GPU-s에서 2PD/1V를 골랐다.
같은 Probe의 Regret은 0%로 내려갔다.
1PD/2V에서 512번째 제출 시점의 미완료 D/V RPC는 672/0개였다.
작은 V Queue와 큰 D 정체가 혼합 부하에서도 함께 나타났다.
[혼합 부하의 실측과 자격](pdv_uncertainty_aware_heldout_online_summary.md).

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

## 잠근 최종 비교의 선택 결과

기본 여덟 Family에서 16개 시작의 등록 후보를 모두 측정했다.
이 중 유한 코호트 적격 후보가 있는 시작은 13개였다.
적격 후보가 없는 세 시작에는 Regret을 정의하지 않았다.
Regret은 공통 분모의 30초 또는 등록된 60초 완료 Goodput으로 계산했다.
동률은 Final p95로 비교했다. Goodput Regret 0%가 같은 p95를 뜻하지는 않는다.
아래 부적격 선택의 분모는 보류를 제외한 실제 선택 수다.

| 정책 | Regret 표본 | 중앙값 / p90 / p95 / 최악 | 적격 누락 | 부적격 선택 |
|---|---:|---:|---:|---:|
| 고정 Hybrid B1 | 13 | 0 / 100 / 100 / 100% | 3/13 | 6/16 |
| 과거 보정 B7 | 13 | 0 / 100 / 100 / 100% | 4/13 | 1/10 |
| B6 TriInfer-style | 13 | 0 / 100 / 100 / 100% | 3/13 | 6/16 |
| 실제 경험적 균등 Profile | 11 | 0 / 100 / 100 / 100% | 4/11 | 7/14 |
| 등록 Halving | 10 | 100 / 100 / 100 / 100% | 9/10 | 12/13 |
| A1 순위만 | 13 | 100 / 100 / 100 / 100% | 8/13 | 11/16 |
| D4 순위만 | 13 | 5.48 / 100 / 100 / 100% | 5/13 | 8/16 |
| D4 + 일반 사용자 Queue | 13 | 0 / 0 / 0 / 0% | 0/13 | 3/16 |
| D4 + 사용자 및 V Queue | 13 | 0 / 0 / 0 / 0% | 0/13 | 3/16 |
| D4 + 사용자/V Queue 및 Burst | 1 | 0 / 0 / 0 / 0% | 0/1 | 3/4 |
| D6 + 유료 Scout 및 V Queue | 3 | 100 / 100 / 100 / 100% | 3/3 | 3/3 |

정책의 지원 집합이 다르다. 표본이 다른 행의 순위를 직접 비교하지 않는다.
적격 최선이 정의된 13개 시작에서 B6의 Top-3 Recall은 8/13이었다.
일반 Queue와 V 추가 정책은 각각 13/13이었고 해당 최선을 실제로 시험했다.
이는 등록해 측정한 배치의 Recall이다. 전체 배치 공간의 Recall이 아니다.
유료 Scout 정책은 세 시작의 적격 최선을 모두 첫 순위에 뒀지만 하나도 시험하지 않았다.
순위와 실제 후보 보호는 서로 다른 문제다.
등록 Halving의 대체 규칙은 3/4GPU 및 혼합 부하의 별도 대조다.
같은 비용의 대체 규칙이 일반 Profile의 차이를 줄였다.
B6의 적격 누락 세 건에는 원래 Agg Arm의 측정 중 JIT 결격이 있었다.
모든 등록 배치가 Warm/JIT 자격을 충족한 13개 시작만 남기면 적격 기준점은 10개다.
이 대조에서 B6의 p90/p95/최악 Regret은 0.76%/4.19%/7.62%였다.
B6의 적격 누락은 0/10이었다.
일반 Queue와 V 추가 정책의 Regret은 이 대조에서도 같았다.
작은 표본의 p95를 운영의 Tail 실패 확률로 해석하지 않는다.

V 추가 정책과 일반 Queue는 같은 상한을 적용한 16개 시작에서 동일한 배치를 골랐다.
각 Family에서 한 번만 청구한 실제 예약의 합은 각각 19,617.158 및 19,868.744 GPU-s다.
B6는 같은 Family에 19,284.054 GPU-s를 예약했다.
같은 상한은 같은 지출이 아니다.
두 Queue 정책의 작은 예약 차이를 V 신호의 인과적 이득으로 사용하지 않는다.
[정책과 예산](pdv_matched_profiling_budget_summary.md) · [집계 및 자격 민감도](../pdv_uncertainty_aware_placement/artifacts/README.md).

## 실행 범위와 신규성

H100 80GB 여덟 대에서 Native vLLM 0.32.0+cu129 (`g5df63a720`)와 NIXL 1.4.1을 사용했다.
같은 배치 비교에서 Native Model Forward와 Search 계약을 유지했다.
과소예측과 실제 Queue 정체를 다른 위험으로 취급했다.
요청당 실제 D/V 수요의 미래값은 Oracle에만 제공했다.
봉인한 Profile에서는 보정 또는 유료 Scout와 현재까지의 관측만 썼다.
기본 Final은 개발과 겹치지 않는 문제 분할에서 측정했다.
공통 Sampler 확인은 예외다. 이 확인에는 원래 4GPU Final 문제를 다시 사용했다.

M2의 ThinkPRM N512 개발 대조는 PD/V의 p95가 Agg보다 51.48% 짧았다.
해당 두 배치는 관측한 창에서 안정적이었다.
이 대조는 새 선택기의 Final 일반화가 아니다.
M4에서는 품질 비열등성을 입증하지 못했다.
M5는 Native TP1 및 TP2를 실행했다.
높은 부하에서 JIT 결격이 있어 Agg와 Hybrid 간의 자격을 갖춘 성능 우위를 주장하지 않는다.
과학 및 코딩에서 Verifier 품질과 최종 선택 일반화는 입증하지 못했다.
[Verifier 실행 부록](pdv_uncertainty_aware_verifier_execution_appendix.md).

TriInfer의 정식 Runtime을 재현하지 않았다.
B6는 단계 수요, Memory Pruning, Template, SLO Capacity와 제한된 Native Replay를 사용하는 Adaptation이다.
정확도, 예측 또는 Profile 축소가 실제 선택을 바꿀 때만 독립적인 Method 이득으로 간주한다.
Presage 등 관련 연구도 후속 단계에 남은 잠재 수요를 다룬다.
새 관측 자체를 최초 기법이라고 주장하지 않는다.
[선행 연구와 신규성 경계](pdv_method_ii_prior_art.md).

## 재현 경계

최적 배치는 실제 측정한 등록 후보의 Restricted Best다.
공통 Deadline 분모의 완료 Goodput과 Drain 포함 등록 Goodput을 나눈다.
물리 예약 시간, Host V RPC 및 시계열 토큰 수를 GPU Kernel Active Time으로 표시하지 않는다.
품질은 고유 문제 단위의 paired 정확도 차이다.
Profile 예산에는 Weight Loading, Warm-up, 실패, Drain 및 사용한 유료 Scout를 포함한다.
독립 최종 비교 비용은 Profile 비용과 분리한다.

## 실행 및 반환

Method 범위의 실제 물리 예약은 84.193 GPU-hours였다.
별도 Motivation, 미예약 대기 및 승인 Burner 시간은 포함하지 않았다.
예약한 Scope 110개와 예약 전 취소 58개를 기록했다.
미종료 Scope는 없었다.
이 합계는 160 GPU-hours 상한 안이다.
Method 시작부터 마지막 Native 반환까지 약 18시간 18분이었다.
그 사이에 별도의 Priority Motivation을 수행했다.

기본 Final, Hidden 확인 및 Runtime 확인에서 22개 시작의 81개 Arm을 잠근 증거로 보존했다.
총 제출은 60,928건이었다. 이 값은 새로운 고유 문제 수가 아니다.
개발과 보정을 포함한 Trace Receipt는 142개다.
Warm/JIT 결격, 검증 미완료, 시작 실패와 예약 전 취소를 별도로 보존했다.
원래 Checkout의 HEAD와 Index는 이전 상태와 일치했다.
2026-12-08 10:08:46 KST에 GPU 0–7의 승인 Burner에서 새 Token 생성 진행을 확인했다.

[실행 Receipt](../pdv_uncertainty_aware_placement/artifacts/README.md) · [영어 그림과 Viewer](../pdv_uncertainty_aware_placement/figures/README.md) · [재현 절차](../pdv_uncertainty_aware_placement/REPRODUCE.md).

## 다음 연구

고정 배치의 검증 수용량 문제를 후속 연구의 근거로 유지한다.
새 선택기의 핵심 문제는 현재 위험 신호를 더 추가하는 일이 아니다.
유료 Scout를 한 뒤에도 가장 강한 기존 후보의 최소 시험 비용을 확보하는 문제다.
M3 반례의 짧은 개발 자료에서 이 후보를 실제로 시험한 대조는 Agg를 골랐다.
그 대조를 기존 Final에 소급 적용하지 않았다. 새로운 독립 비교가 필요하다.

후속 비교에서는 새 Profile 예산 안에 조기 시험할 기존 후보의 슬롯을 먼저 등록한다.
안정성을 보여줄 충분한 관측 전에는 적격으로 확정하지 않는다.
일반 대조가 놓치는 조건을 먼저 확인한 뒤에만 Hidden Demand를 선택 신호로 다시 시험한다.
검증 후보의 비용이나 양을 낮추는 Search 변경과 같은 GPU 예산에서의 배치 변경은 분리한다.

[Spec](pdv_uncertainty_aware_placement_poc_spec.md), [실패 분류](pdv_previous_method_failure_taxonomy_summary.md), [Oracle](pdv_demand_capacity_oracle_decomposition_summary.md), [공동 수요](pdv_joint_search_demand_prediction_summary.md), [Scouting](pdv_uncertainty_aware_scouting_summary.md), [같은 예산](pdv_matched_profiling_budget_summary.md).
