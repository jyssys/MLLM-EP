# PDV Method II: 잠근 Native Hold-out

> 실행 중인 연구 장부다. 아래에는 평가를 마친 시작만 표시한다.

## 평가 규칙

각 Family의 Native 측정 전에 모델과 후보별 선택을 고정했다.
Profile과 Final의 문제를 분리했다.
같은 시작의 후보는 동일한 문제, Seed, Open-loop 도착선 및 물리 GPU 집합을 사용한다.
제한한 후보 중 완전한 비교가 있는 셀만 Restricted Best에 사용한다.
Raw 정확도 하한과 paired −3%p 품질 기준을 구분한다.
Warm-up 또는 측정 JIT가 부적격인 Arm은 그대로 기록한다.

유한 코호트 적격과 같은 실행 안의 지속 부하 자격을 따로 계산한다.
Reasoning Goodput의 공통 분모는 제출 창과 마감 시간의 합이다.
Drain 포함 등록 Goodput도 함께 보존한다.
엄격한 내부 Interactive Decode는 별도다.

## M1 2GPU, 3.05 req/s: 첫 시작

Qwen3-8B, Scoring PRM 7B, Beam 4 간격 1, 512건과 256개 고유 문제다.
네 배치 모두 Warm-up 및 측정 JIT Gate를 통과했다.
PD/V는 유일한 30초 유한 코호트 적격 배치였다.
PD/V의 30초 완료는 473/512건이고 Agg는 391/512건이었다.
Final p95는 각각 33.671초와 45.458초였다.
PD/V의 paired 정확도 차이는 −0.39%p [95% CI −1.95, +1.17]%p다.
지속 부하에서 적격으로 판정된 배치는 없었다.
같은 실행의 PD/V 사용자 미완료 요청은 30 → 44 → 59 → 76개였다.
같은 시점의 V 미완료 RPC는 6 → 8 → 4 → 7개였다.
작은 V RPC Queue가 전체 Search의 안정성을 보장하지 않는다.

고정 Hybrid, B6, 경험적 균등 Profile 및 Fixed Long도 PD/V를 골랐다.
따라서 더 빠른 배치를 선택한 새 Method의 근거는 아니다.
이 Family의 동일 선택에 대한 예약 비용은 [비용 보고서](pdv_matched_profiling_budget_summary.md)에 있다.

## M1 2GPU의 세 독립 시작

같은 등록 Family를 세 번 실행했다.
모든 시작의 네 배치가 측정 자격을 얻었다.
PD/V의 30초 완료는 473/512, 472/512, 481/512건이다.
Agg DP2는 391/512, 406/512, 402/512건이다.
PD/V가 세 시작 모두 유한 코호트에서 유일한 적격이었다.
지속 부하에서는 세 시작 모두 적격 배치가 없었다.

세 쌍의 p95 비율 중앙값은 0.711이다.
시작 단위 평균 비율의 Bootstrap 95% CI는 [0.659, 0.741]이다.
중앙값 기준 감소는 28.93%다.
30초 완료 Goodput은 공통 분모 기준 19.65%, Drain 포함 20.67% 높았다.
30초 정답 Verified Goodput은 각각 11.37%와 12.32% 높았다.
엄격한 Decode 통과율은 PD/V에서 26.37%, 35.55%, 36.33%였다.
Agg는 세 시작 모두 0%였다.
95% Decode 관문은 어느 쪽도 충족하지 못했다.

같은 256개 고유 문제를 시작별로 반복했다.
문제 단위 paired 정확도 차이는 +0.26%p [95% CI −0.78, +1.37]%p였다.
−3%p 비열등성을 충족했다.
B6, 균등 경험 Profile 및 고정 Hybrid가 모두 같은 PD/V를 골랐다.
측정한 최고 적격을 찾았지만 이 역시 신규 배치 성능 효과가 아니다.

동일 PD/V 선택에서 새 확인 비용의 차이는 `pdv_matched_profiling_budget_summary.md`에 있다.
과거 프로파일을 이미 가진 고정 Hybrid와 비교할 때 새 예약 시간의 절약이 0 GPU-s보다 낮을 수는 없다.
비용 감소는 더 긴 새 확인을 요구하는 비교에만 적용한다.

## M3 Omni-MATH 간격 4: Runtime Gate에 민감한 비교

Qwen3-14B, Scoring PRM 7B, Beam 2 간격 4, 1.50 req/s, GPU 0–1이다.
마감은 60초다.
서로 다른 문제 192개에서 512건을 제출했다.
이 Family의 독립 시작은 한 번이다.

| 배치 | 60초 내 검증 / 512 | Final p95 | 정답 / 512 | 관측 안정성 | 자격 |
|---|---:|---:|---:|---|---|
| Agg DP2 | 512 | 32.774초 | 103 | STABLE_OBSERVED | 측정 중 Top-p JIT. DIAGNOSTIC |
| PD/V | 512 | 33.644초 | 106 | STABLE_OBSERVED | 적격 |
| PV/D | 512 | 33.187초 | 114 | STABLE_OBSERVED | 적격 |
| P/DV | 399 | 70.959초 | 103 | UNSTABLE_OBSERVED | 마감 기준 미달 |

실제로 검증한 적격 중 PD/V와 PV/D는 같은 공통 60초 완료 Goodput을 기록했다.
PV/D는 p95에서 1.36% 짧았다.
고정 Hybrid B1 대비 품질 차이는 +1.39%p [−1.39, +4.17]%p였다.
일반 사용자 Queue와 그에 V Queue를 더한 정책 모두 PV/D를 골랐다.
해당 두 정책의 실제 비용은 1,763.53 및 1,765.08 GPU-s였다.
B6 및 균등 경험 Profile은 Agg를 골랐다.
비용은 1,784.51 및 1,773.40 GPU-s였다.

등록한 Warm/JIT 자격으로 계산하면 두 Agg 선택의 Regret은 100%였다.
이 차이는 Agg의 처리 용량 저하나 Verification-specific 예측 개선을 입증하지 않는다.
Agg는 모든 마감을 충족했지만 측정 중 JIT 때문에 적격에서 제외됐다.
B1 대비 목표인 15% 지연 또는 Goodput 이득도 달성하지 못했다.
새 Sampler 시작 대조는 개발 자료로 분리했다.
처음 Native 결과의 자격을 소급해서 바꾸지 않는다.

### 새로운 문제와 공통 Sampler Warm 확인

GPU 4–5의 새 확인 코호트에서 Agg, PD/V와 PV/D를 비교했다.
원래 설정과 같은 1.50 req/s, Beam2 간격 4 및 60초 기준이다.
고유 문제 128개를 512건으로 반복했다.
모든 배치에 같은 Native 시작 Sampler 호출 절차를 사용했다.
기존 N512의 측정 중 JIT 자격은 바꾸지 않았다.

새 시작에서 세 배치 모두 512/512개가 60초 내에 끝났다.
모두 Warm/JIT 관문을 통과했다.
세 p95는 32.594초, 33.475초 및 32.186초다.
PV/D는 Agg보다 1.25% 짧았다.
공통 Deadline Goodput은 같다.
PV/D의 Agg 대비 정확도 차이는 +0.39%p [−2.34, +3.32]%p였다.
이 확인에는 이전에 선택한 결과를 고정해 비교했다.
GPU 집합이 바뀌었으므로 Profile 비용의 별도 반복으로 세지 않는다.

Agg에서 이전의 JIT 기반 Regret 100%는 이번 확인에서 재현되지 않았다.
이전 Scope의 결격은 삭제하지 않는다.
그 결격과 새 Method의 검증 수요 예측 이득은 다르다.

## M1 4GPU, 4.65 req/s: 첫 장기 시작

같은 GPU 4–7, Beam4 간격 1에서 1,024건을 제출했다.
고유 문제는 256개다.
네 배치 모두 Warm/JIT 관문을 통과했다.

| 배치 | 30초 검증 / 1,024 | Final p95 | 완료 Goodput | 관측 안정성 및 자격 |
|---|---:|---:|---:|---|
| Agg DP4 | 946 | 31.216초 | 3.784/s | 안정 관측, 적격 |
| 2PD/2V | 1,024 | 19.899초 | 4.096/s | 안정 관측, 적격 |
| 3PD/1V | 142 | 119.105초 | 0.568/s | 불안정 관측, 부적격 |
| Full 1P/2D/1V | 131 | 120.856초 | 0.524/s | 불안정 관측, 부적격 |

2PD/2V는 Agg보다 p95가 36.25% 짧았다.
공통 관측 분모의 완료 Goodput은 8.25%, 정답 Verified Goodput은 1.83% 높았다.
문제 단위 정확도 차이는 +0.195%p [95% CI −1.465, +1.758]%p였다.
−3%p 비열등성을 충족했다.
2PD/2V의 엄격한 Decode 통과율은 25.49%였다.
95% 목표는 이 시작의 어떤 배치도 충족하지 못했다.

첫 시작에서 B6는 Agg를, 고정 Hybrid와 B7은 2PD/2V를 골랐다.
원래 Halving은 3PD/1V를 골라 Regret이 100%였다.
최종 N512 후보만 남기는 사전 등록 Halving 대조는 같은 Profile 비용으로 2PD/2V를 골랐다.
이 대조의 Regret은 0%였다.
따라서 원래 Halving과의 큰 차이를 신규 V 정책의 이득으로 보지 않는다.

이 절은 4GPU의 독립 시작 한 번만 다룬다.
원본 결과는 `review/core4a_first_start_0215/heldout.json`이다.
SHA-256은 `babfcbabb42f940d87cc550f359e862ad61b613929e438449cdc97c0f53bafb7`이다.

## M3 Omni-MATH 간격 1: 첫 장기 시작

Qwen3-14B, Scoring PRM 7B, Beam4 간격 1, 1.25 req/s 및 GPU 2–3이다.
고유 문제는 192개고, 전체 제출은 512건이다.
네 배치 모두 Warm/JIT 관문을 통과했다.
Agg만 60초 유한 코호트 및 관측 지속 부하 기준에서 적격이었다.

| 배치 | 60초 검증 / 512 | 전체 검증 / 512 | 관측 Final p95 | 정답 / 512 |
|---|---:|---:|---:|---:|
| Agg DP2 | 510 | 512 | 52.150초 | 116 |
| PD/V | 171 | 512 | 129.137초 | 103 |
| PV/D | 181 | 510 | 108.333초 | 110 |
| P/DV | 29 | 307 | 294.515초 | 62 |

지연 분포는 완료가 관측된 요청에 해당한다.
P/DV의 검증 미완료 결과는 마감과 정확도 분모 512개에서 제외하지 않았다.
세 Hybrid의 지속 관측은 불안정이었다.
모든 배치의 엄격한 Decode 통과율은 0%였다.

B6, B7과 일반 및 V 위험 Profile은 Agg를 골랐다.
고정 PD/V와 이 Family의 유료 Scout 통합 정책은 PD/V를 골랐다.
첫 시작의 이 두 선택은 적격 배치를 놓쳤다.
Scouting 자체의 Joint Demand 예측은 전보다 정확했다.
하지만 유료 Scout 뒤의 Profile 예산 할당은 첫 순위 Agg를 시험하지 않았다.
모델의 점 예측과 실제 배치 선택 문제를 구분한다.

원본은 `review/core2b_first_start_0226/heldout.json`이다.
SHA-256은 `5e7b50aaaa55a9297fdb5c70b0c83cf7eba80921403da73189df694ccce33a72`다.

## 원본

원본은 `/home/esjung/external/pdv-uncertainty-aware-20261207` 아래다.
첫 시점의 M1 평가에는 `review/core2a_s1/heldout.json`을 사용한다.
M3 간격 4의 `review/omni_gap4_heldout/heldout.json` SHA-256은 `d38c9d54141e2d78c3aaed7c052decf9c5cea82c551d8d560dc6e609ba783789`다.
각 파일에 실제 배치 추적 SHA-256과 선택 비용이 있다.
