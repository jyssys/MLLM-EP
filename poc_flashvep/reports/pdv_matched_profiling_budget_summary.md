# PDV Method II: 같은 Profile 예산의 비교

## 등록 절차

동일 Model Pair, Search, GPU 집합 및 Profile 도착선의 후보 정책을 비교한다.
정책별 GPU-seconds의 상한은 같다.
실제 사용량은 다를 수 있다.
같은 상한에서의 성능과 실제 사용한 비용을 각각 보고한다.

Native Cold 예약에서 Weight Loading, Warm-up, 실행, Drain, 종료, 실패를 포함한다.
실제 Scout 비용을 사용한 정책은 같은 상한 안에서 먼저 지불한다.
하나의 배치를 선택한 뒤 실행한 독립적인 Final 시작은 이 Profile 비용에서 제외한다.
하나의 선택을 Final 시작 세 개에서 사용해도 Profile 비용은 한 번만 계상한다.

현재의 2GPU 주요 상한은 M1 1,470 GPU-s, M3 1,860 GPU-s다.
3GPU 및 4GPU에서 Core 상한은 각각 2,480 GPU-s와 3,220 GPU-s다.
3GPU Burst+Mixed 부하는 2,440 GPU-s다.
더 큰 GPU 수의 상한은 해당 Profile 등록을 참조한다.
본 절은 고정한 상한이다. 사용량 또는 개선 결과가 아니다.

## 평가 경계

공통 Deadline 관측 분모로 Reasoning 완료 Goodput을 계산한다.
Drain 포함 등록 Goodput도 별도로 기록한다.
두 선택이 동일한 배치를 골랐다면 같은 배치의 Native 성능을 사용한다.
이 경우 실제 예약 시간 절약은 검증할 수 있지만 배치 성능 향상으로 세지 않는다.

같은 상한에서 실제 비용이 더 낮고 Regret이 늘지 않은 조건을 별도로 표시한다.
같은 선택 품질에서 30% 비용 감소는 사전 목표다.
동일한 Goodput이나 선택이 입증되지 않은 경우 비용 절약으로 승격하지 않는다.
측정 후보 중 적격이 하나도 없는 셀은 Regret을 정의하지 않는다.
누락 배치가 있는 셀을 완전한 Restricted Oracle로 사용하지 않는다.

`budget_receipts.py`는 GPU 예약 간격과 분리된 실제 비용을 검증한다.
`compare_profiles.py`는 잠근 선택 결과와 같은 시작의 성능을 비교한다.

## 먼저 완료한 Core의 Profile 결과

다음 값은 선택에 사용한 별도 Profile이다.
Final 성능은 아니다.
비용은 정책 내부에서 측정한 예약 시간이다.
Final 비교에서는 Scope 시작 및 종료 비용을 더한 Lease 값을 사용한다.

| 조건 | Policy | 사용 GPU-s | 선택 |
|---|---|---:|---|
| M1 2GPU, QPS 3.05 | TriInfer-style 고정 Replay | 1,329.72 | PD/V |
| M1 2GPU, QPS 3.05 | Successive Halving | 1,395.06 | PV/D |
| M1 2GPU, QPS 3.05 | 일반 마감 관측 | 1,252.02 | PD/V |
| M1 2GPU, QPS 3.05 | 전체 Queue + V 관측 | 1,346.40 | PD/V |
| M3 2GPU, Omni-MATH, QPS 1.25 | TriInfer-style 고정 Replay | 1,463.20 | Agg DP2 |
| M3 2GPU, Omni-MATH, QPS 1.25 | Successive Halving | 1,718.42 | PD/V |

M1에서 V 관측은 일반 관측보다 94.37 GPU-s를 더 사용했지만 선택은 같았다.
V 관측의 PV/D 대조는 N128에서 마감이 지난 37개를 모두 제때 끝냈다.
일반 마감 규칙을 그 실행에 적용하면 거기서 멈춘다.
전체 사용자 Queue 규칙도 V 관측 규칙과 같이 연장한다.
N256으로 연장한 실제 실행에서 30초 완료율은 83.59%였다.
이 사례는 관측 연장의 가치를 보여준다.
V 신호 자체가 더 나은 배치를 선택했다는 증거는 아니다.
