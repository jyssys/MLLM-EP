# PDV Method II: Scout 정보의 가치와 예약 비용

## 결론

M3 Omni-MATH 개발 대조에서 완전 Scout 32개는 D와 V 입력의 과소예측을 줄였다.
두 Round만 실행한 Scout는 같은 효과를 내지 못했다.
완전 Scout가 받은 추가 정보의 가치와 GPU 예약 비용은 별도로 평가한다.

## 실제 Native 대조

Qwen3-14B 및 7B Scoring PRM을 사용했다.
Beam Width 4와 검증 간격 1을 고정했다.
개발 Target은 유효 문제 48개다.
Scout와 Target 사이에 같은 문제 지문은 없다.
Target 평균은 D 2,888.125 tokens/request, V 후보 55.000개/request, V 입력 16,713.979 tokens/request였다.
초기 Predictor에는 Target의 입력 토큰 평균도 제공하지 않았다.

| Scout | 관측한 고유 문제 | D 상대 오차 | V 후보 상대 오차 | V 입력 상대 오차 | Warm-resident GPU-s | Cold-equivalent GPU-s |
|---|---:|---:|---:|---:|---:|---:|
| 없음, D4 | 0 | −30.68% | −1.21% | −18.51% | 0 | 0 |
| 초기 두 Round | 8 | −32.05% | −1.21% | −16.99% | 289.41 | 530.47 |
| 초기 두 Round | 16 | −30.35% | −1.21% | −10.53% | 298.90 | 539.97 |
| 완전 Search | 32 | −1.14% | −0.24% | −1.83% | 403.13 | 643.20 |

초기 두 Round의 8개와 16개는 사전 지정 경계에서 중단했다.
각 실행의 32개 Warm-up 요청은 완전 Search와 검증을 마쳤다.
조기 종료된 요청을 성공 답변 또는 품질 평가로 세지 않았다.
완전 Scout의 두 비용은 동일 서버 Suite 내에서 측정한 것이다.
Cold-equivalent는 공유 설정 및 종료 시간을 더한 값이다.
별도 Cold 예약의 실제 청구와 구분한다.
모든 비용은 물리 GPU 수를 곱한 예약 시간이다. 커널 시간은 아니다.

별도 Cold 예약에서 완전 Scout 32개를 다시 실행했다.
32/32개가 검증을 마쳤고 측정 JIT가 없었다.
실제 예약 비용은 683.568 GPU-s였다.
이 Scout의 보정 예측은 D 2,871.812, V 후보 54.867, V 입력 16,736.588이었다.
같은 Target에 대한 상대 오차는 D −0.56%, V 후보 −0.24%, V 입력 +0.14%다.
이 보정은 등록 시점의 첫 번째 배치 또는 후보 순서를 바꾸지 않았다.
실제 비교에서는 1,860 GPU-s의 대조군 상한에서 683.568 GPU-s를 차감한다.
나머지 Profiling 한도는 약 1,176.432 GPU-s다.

## 해석

초기 두 Round에서 후보 수와 문맥은 일부 관측할 수 있다.
나머지 Round의 생성 길이는 관측할 수 없다.
이 개발 대조에서 그 제한은 D 예측에 중요했다.
초기 Scout는 배치 선택을 개선했다는 증거 없이 비용만 줄인 후보로 남겨 둔다.
정확한 수요 예측만으로 최적 배치를 찾았다고 판단하지 않는다.

## 재현

`scout_design.py`는 완전 및 초기 Round Suite를 생성한다.
`scout_audit.py`는 실제 지문 분리, 중단 수, Warm-up, 비용을 확인한다.
Source는 `review/m3_cold_scout_audit.json`에 있다.
실행 Root에는 `m3_dev_pdvu_scout_p1`과 `m3_dev_pdvu_early_p1_after_motivation1` 원자료가 있다.
독립 Cold Scope는 `m3_dev_pdvu_solosc32_p1`과 같은 ID의 Lease를 참조한다.
최초 선택과 순위는 `design/core2b_scout.forecast.json`에 있다.

## 유료 Scout 뒤의 Probe 배정 반례

M3 Omni-MATH Beam 4 간격 1에서 D6의 첫 순위는 Agg DP2였다.
전체 예산 1,860 GPU-s에서 Scout의 실제 683.568 GPU-s를 먼저 차감했다.
그 뒤의 Native Profile 예약은 695.324 GPU-s였다.
두 비용의 합은 1,378.892 GPU-s다.

등록한 세 후보 정책은 첫 Agg를 실측하지 못했다.
정해진 최소 관측을 다른 두 후보에 남기면 Agg의 첫 Probe를 시작할 예산이 부족했다.
후보를 하나 건너뛴 다음에는 남길 최소 관측 수가 줄었다.
PD/V의 N128 Profile을 수행해 128/128개가 60초 안에 끝났다.
이 정책은 PD/V를 선택했다.
D6이 첫 순위를 바꾼 것은 아니다.
Scout 비용이 남은 Probe의 유효 순서를 바꾼 것이다.

순위와 Scout 비용을 그대로 두고 동시에 고려할 후보를 두 개로 줄인 개발 대조를 등록했다.
최초 독립 Final의 선택 또는 문제 집합에는 이 새 대조를 넣지 않았다.
개발 자료는 `m3_profile_core2b_scout_joint_scout/choice.json` 및 별도 등록 대조 `m3_profile_core2b_scout_rankfirst`다.

두 후보 대조에서 첫 Agg Probe가 실행됐다.
유효 검증은 128/128개였고 Final p95는 49.090초였다.
Scout 683.568 GPU-s를 포함한 실제 예약 청구는 1,368.280 GPU-s였다.
이 Probe는 Agg를 선택했다.
같은 순위와 비용 상한의 세 후보 계획은 PD/V를 선택했다.
순위를 바꾸지 않아도 예산 배정이 선택을 바꾼 실측 반례다.
어느 배치가 최종 부하에서 더 좋은지는 이 개발 Profile만으로 결정하지 않는다.

### 첫 잠근 새 문제에서의 예측과 선택

동일 M3 Family의 첫 Native Final에서 Agg는 512/512개 검증을 완료했다.
동일하게 정한 Agg 기준의 실제 요청당 D 출력 및 V 입력은 2,921.78개 및 16,983.11개였다.
A1의 상대 오차는 각각 −41.67% 및 −27.42%였다.
D4는 −31.48% 및 −19.80%였다.
유료 N32 Scout를 사용한 D6은 −1.71% 및 −1.45%였다.
Scout와 Final의 고유 문제는 겹치지 않았다.

D6 점 예측은 Agg를 선택했다.
그러나 같은 비용 상한에서 실제 통합 Profile은 Agg를 시도하지 못했고 PD/V를 선택했다.
첫 Final 시작에서 60초 검증은 Agg 510/512 및 PD/V 171/512개였다.
길이 추정 개선이 실제 선택 개선을 보장하지 않는 반례다.
다른 순서의 Rank-first 비용 대조를 원래 잠근 Final 정책으로 소급하지 않았다.
