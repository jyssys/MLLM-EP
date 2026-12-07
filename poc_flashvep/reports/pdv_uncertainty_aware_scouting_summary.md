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
