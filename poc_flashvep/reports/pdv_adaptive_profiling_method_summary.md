# PDV Method II: 지속 부하 위험을 반영한 Profile

## 가설과 실제 실행

짧은 Trace에는 오랫동안 대기한 요청이 충분히 드러나지 않을 수 있다.
짧은 Trace의 완료 요청만 보면 Deadline 적격을 과대평가할 수 있다.
다음 도착까지 이미 진행된 요청은 Drain하지 않는다.
같은 Open-loop 실행에서 N32, N64, N128, N256 등 관측 창을 연장한다.
Deadline이 아직 지나지 않은 요청을 성공으로 세지 않는다.
연장을 끝내면 이미 제출한 요청을 Drain한다.
Drain 뒤의 최종 결과는 중간 의사 결정 시점의 관측과 구분한다.

고정 세 후보, 균등 예산, Successive Halving, 긴 Replay를 대조한다.
일반 순차 Policy는 이미 관측한 Deadline의 상·하한만 사용한다.
전체 Queue 대조는 지속적인 사용자 미완료 요청 증가를 추가한다.
V 위험 Policy는 그 위에 V RPC가 요청 수와 자체 제출량 대비 늘어나는지도 본다.
Burst Policy는 시간 구간의 V 후보 집중도를 더한다.
이 규칙의 구간은 Decision Heuristic이다. 독립 표본의 신뢰구간이 아니다.

## 기존 Trace의 반례

기존 장기 실행 184개에서 Native 규칙을 시간 순서대로 재적용했다.
Native에서 실제로 중단한 실험은 아니다.
재연산한 규칙은 원래 Queue를 바꾸지 않았다.

| 정책 | 조기 적격 판단 | 장기 적격에 실패한 조기 판단 | 일반 정책보다 연장 |
|---|---:|---:|---:|
| 일반 순차 | 25 | 10 | 0 |
| 전체 사용자 Queue | 17 | 2 | 8 |
| 전체 Queue + V | 17 | 2 | 8 |
| 전체 Queue + V + Burst | 17 | 2 | 8 |

이 184개에서는 전체 Queue와 V 정책의 종료 시점이 같았다.
V 전용 신호의 독립적인 선택 이득을 입증하지 못했다.
이 결과는 같은 GPU 비용의 배치 선택 비교가 아니다.

별도 개발용 분류에서는 N64의 장기 불안정 판정 AUC가 전체 사용자 신호 0.583, V 신호 추가 0.672, D/V 신호 추가 0.701이었다. 비교 셀은 150개였다.
D/V 신호의 Brier Score 차이는 −0.0386 [−0.0598, −0.0186]이었다.
동시에 임계값 0.5의 False-feasible 수는 17 → 21이었다.
AUC 개선과 실제 적격 선택은 다른 결과다.
N128의 Deadline 분류에서는 D/V 추가가 AUC를 높이지 않았다.

## 실제 비용과 절차

동일 물리 GPU 수의 상한을 등록한다.
기동, Weight Loading, Warm-up, 연장, Drain, 실패 시도, 종료를 기록한다.
Scout가 정책의 수요 예측에 포함되면 실제 예약 시간을 차감한다.
이후 Native Final Hold-out 측정은 선택기의 Replay 비용과 분리한다.
짧은 실행에서 적격이던 후보는 장기 적격이 확정된 후보가 아니다.
선택을 보류했어도 실제 측정 후보 중 적격이 있었다면 Regret은 100%다.

기존 자료의 출처는 `review/historical_prefix_decisions_with_queue.json` 및 `review/queue_signal_ablation_post_motivation.json`이다.
실제 실행과 최종 판정은 별도 Native Held-out 보고서를 사용한다.
