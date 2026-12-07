# PDV Method II: Verification Burst와 예측

## 통제된 입력: 실제 Fixed Replay

기존 Qwen2.5-Math-PRM-7B Native 4개 쌍의 원본을 다시 집계했다.
각 부하에서 후보 순서와 입력 Shape가 같다.
같은 V Worker, KV 설정과 30초 제출 계획을 사용했다.
같은 평균 후보 수를 일정한 간격과 0.5초 주기의 덩어리로 제출했다.

| 계획 후보/s | 후보 수/Arm | V 입력 토큰/Arm | 일정 도착 Group p95 | Burst Group p95 |
|---:|---:|---:|---:|---:|
| 80 | 2,400 | 528,877 | 82.50–84.29 ms | 278.57–288.33 ms |
| 120 | 3,600 | 793,368 | 73.79–83.29 ms | 408.23–412.12 ms |

모든 재생 Arm은 제출 후보를 모두 완료했다.
120 후보/s의 실제 첫·마지막 제출 간격은 일정 도착 29.932–29.933초, Burst 29.503–29.505초였다.
계획 제출률은 같았다. 끝점 간격은 마지막 Burst의 경계 때문에 달랐다.
측정 중 Shape JIT는 없었다.
동일 입력의 PRM Score는 float 정밀도의 작은 차이만 보였다. 최대 paired MAE는 0.00001226이었다.
Group p95는 Fixed Replay의 Host RPC 경계다. 물리 GPU Demand와 구분한다.

## Live Placement 이전의 제한

Burst는 Average Capacity만으로 Verification Tail을 설명하기 어려운 반례다.
특정 배치에서 관측한 V 도착은 다른 배치의 외생 입력이 아니다.
같은 사용자의 후속 V 도착은 앞선 Generator 및 V 성능에 의존한다.
향후 실제 V Trace를 배치 선택기의 입력으로 사용하지 않는다.

기존 Long Trace의 N128 Queue 분류에서는 일부 Burst Feature가 개발 Brier Score를 개선했다.
그러나 실제 종료 규칙을 과거 184개 Trace에 적용하면 Burst와 전체 사용자 Queue의 조기 종료는 같았다.
이 관측으로 Method C의 독립 이득을 입증할 수 없다.
실제 신규 Burst Traffic과 동일 비용 대조는 Native Held-out 보고서에서 별도로 판단한다.

## 3GPU의 새 Native Profile

M1 Beam4 간격 1과 4.10 req/s의 Core3a에서 Burst 정책을 실행했다.
실제 Profile 예약은 2,301.738 GPU-s였다. 상한은 2,480 GPU-s다.
정책은 Agg와 2PD/1V를 각각 N512까지 관측했다.
마지막 1PD/2V는 잔여 예산으로 N128까지만 관측했다.
마지막 시점에 마감이 지난 요청은 5개였다.
정책은 제출 종료 후의 128/128 마감 완료를 반영해 1PD/2V를 골랐다.
이것은 N1,024 지속 부하에서 검증한 결과가 아니다.

실제로 수집한 13개 시점에서 같은 Queue 규칙을 다시 적용했다.
전체 사용자 Queue, V Queue 추가, Burst 추가의 정지·연장 행동은 모두 같았다.
실제 로그의 Burst 행동도 이 계산과 모두 일치했다.
따라서 이 Scope의 선택을 Burst 신호에 귀속할 수 없다.
다른 규칙의 반사실 예약 비용이나 이후 Queue는 측정하지 않았다.

원본 감사 파일은 `review/core3a_burst_actual_actions.json`이다.
SHA-256은 `9c5b1de2a8a688f156b448153d2dcdc5cc725f231e2830962fd553941d326258`다.

## Bursty 도착과 혼합 Search의 새 Native Profile

Beam4에 Best-of-4 25%를 섞은 등록 부하를 사용했다.
GPU 세 대와 계획 평균 3.85 req/s의 Bursty 도착선이다.
Burst 정책은 2,440 GPU-s 상한 중 1,602.144 GPU-s를 예약했다.
세 후보를 각각 N128까지 관측했다.
세 후보의 Drain 포함 30초 검증은 각각 128/128개였다.
정책은 2PD/1V를 골랐다.
사용자 Queue와 V Queue 추가의 실제 Scope도 같은 2PD/1V를 골랐다.

이 Scope의 실제 관측 시점은 9개다.
위 일정 도착 대조와 합한 22개 관측 시점에서 Burst를 뺀 규칙과 정지·연장이 모두 같았다.
이는 관측한 Prefix에서의 행동 대조다.
추가 비용이나 새 배치 선택을 Burst 항목의 독립 이득으로 계산하지 않는다.

두 Scope의 감사 파일은 `review/core3_and_mixed_burst_native_audit.json`이다.
SHA-256은 `7b38e84f43c33914abce243151aa58e2d339f64d478376ef9274057e0d26b537`다.

## 재현

기존 원본 출처와 Native Receipt는 `historical/burst_audit.json`에 있다.
`burst_audit.py`는 같은 입력과 점수 차이를 검사한다.
`trace_facts.py`는 50ms, 100ms, 500ms 및 1s의 V 도착을 별도로 기록한다.
`queue_ablation.py`는 기존 Trace의 특성 비교를 재현한다.
`analysis.burst_native_attribution`은 이미 끝난 Native Profile에서 같은 관측 시점의 행동을 대조한다.
