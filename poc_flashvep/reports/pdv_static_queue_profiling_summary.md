# Method III: Native Queue Profile과 배치 선택

## 첫 2GPU Core Calibration

Qwen3-8B와 PRM-7B를 사용했다.
물리 GPU 0–1, MATH, Beam4, 검증 간격 1 및 QPS 2.50이다.
세 배치를 각각 한 번 시작했다.
Agg는 개발 화면에서 고정한 Affinity를 사용했다.
세 배치는 Warm/JIT 자격을 얻었다.
세 Profile은 연속 실행의 N256 상한에 도달했다.

| 배치 | 30초 검증, 첫 N128 | 공동 I, 첫 N128 | Final p95, 첫 N128 (s) | 30초 검증, 전체 N256 |
|---|---:|---:|---:|---:|
| Agg DP2 | 108/128 | 2/128 | 35.550 | 224/256 |
| PD/V | 128/128 | 28/128 | 21.518 | 256/256 |
| PV/D | 122/128 | 85/128 | 28.666 | 233/256 |

선택기가 R에 PD/V를 선택했다. 물리 GPU 0은 PD, GPU 1은 V다.
I 기준 95%를 충족한 배치가 없어 I 선택을 보류했다.
세 배치의 지속 부하 상태는 모두 `CAPACITY_UNCERTAIN`이었다.
첫 N128의 PD/V 원시 정확도는 Agg보다 2.34%p 높았다.
이는 사전 Calibration 결과다. 이 수치로 −3%p 비열등성을 선언하지 않는다.

| 배치 | N128 미완료 사용자 | N256 미완료 사용자 | N128 → N256 미완료 V RPC | Native V Sequence Queue 평균 (ms) |
|---|---:|---:|---:|---:|
| Agg DP2 | 46 | 39 | 7 → 6 | 27.152 |
| PD/V | 24 | 25 | 5 → 9 | 25.510 |
| PV/D | 41 | 63 | 24 → 39 | 909.746 |

N128에서 Agg와 PV/D는 Queue 증가로 계속 관측했다.
PD/V에서도 적격 및 실패를 구분할 표본이 부족해 관측을 계속했다.
PV/D의 V Queue와 미완료 사용자가 함께 늘었다.
Agg에서는 미완료 사용자가 더 많던 시점에도 V RPC만 보면 대기가 작았다.
사용자와 RPC의 수는 Native Sequence Queue와 다른 지표다.
이 두 지점만으로 지속 가능 QPS 또는 Hidden Demand의 독립 효과를 정하지 않는다.

| 비용 항목 | s |
|---|---:|
| Cold startup | 191.170 |
| Client Warm-up | 181.804 |
| Open-loop Replay | 306.000 |
| Drain | 59.138 |
| 나머지 예약 | 38.263 |
| 총 Wall-clock | 776.374 |
| GPU 예약 비용 (GPU-s) | 1,552.749 |

총 제출은 768건이었다. 세 배치 모두 Capped Profile을 사용했다.
이 비용에 최종 Serving 측정을 넣지 않았다.
GPU 예약은 장치 수와 실제 예약 시간의 곱이다. Kernel 실행 시간이 아니다.
이 경우에는 다른 배치와 같은 N512 고정 Replay를 별도로 실행한다.
그 대조는 이 사전 선택을 바꾸지 않는다.

원본은 `review/m1_core2g_m25_profile.json`에 있다.
잠금은 `design/m1_core2g_m25.decision.json`이다.
첫 잠금에는 GPU별 역할을 중복 저장하는 필드가 없다.
고정 Scope의 실제 역할은 등록된 `gen_v=pd,v`와 물리 순서 `[0,1]`에서 확인했다.
잠금 SHA-256은 `b2d4038382b0bce4012f7bc26f1ad6063d8aaeac33f58caf14a72255f85c28a6`이다.
