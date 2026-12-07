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

## 원본

원본은 `/home/esjung/external/pdv-uncertainty-aware-20261207` 아래다.
첫 시점의 M1 평가에는 `review/core2a_s1/heldout.json`을 사용한다.
M3 간격 4의 `review/omni_gap4_heldout/heldout.json` SHA-256은 `d38c9d54141e2d78c3aaed7c052decf9c5cea82c551d8d560dc6e609ba783789`다.
각 파일에 실제 배치 추적 SHA-256과 선택 비용이 있다.
