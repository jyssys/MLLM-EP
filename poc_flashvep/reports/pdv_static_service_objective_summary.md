# Method III: 서비스 목적별 배치

R은 마감 안에 검증을 끝낸 답변을 비교한다.
R의 시작별 성능 기준은 M1에서 30초, M3에서 60초 안에 90% 이상을 검증하는 것이다.
품질 제약을 별도로 적용한다.
생성 V에는 별도의 사전 마감을 사용한다.
I는 5초 TTFT, 33ms/token TPOT, 모든 양의 TBT 34ms 및 Final 60초를 함께 적용한다.
Offered 요청의 95%를 충족해야 I 적격이다.
TTFT, TPOT 및 TBT는 내부 Candidate 전달 지표다. 사용자 Streaming을 측정한 값이 아니다.

## 개발에서 확인한 순위 차이

| 같은 GPU 예산의 조건 | 짧은 Final p95 | 높은 공동 I | 해석 |
|---|---|---|---|
| M1 2GPU, Beam4/K1, QPS 2.50, N64 | PD/V 17.716s | PV/D 46/64 | PV/D는 I 적격 95%에는 못 미쳤다. |
| M1 2GPU, Beam4/K1, QPS 3.05, N128 | PD/V 23.653s | PV/D 71/128 | PV/D의 30초 검증은 113/128이었다. |
| M3 2GPU, Beam4/K1, QPS 1.25, N128 | PV/D 43.335s | PD/V 6/128 | 모든 배치가 60초 검증을 통과했다. I 적격은 없었다. |
| M5 2GPU, Beam2/K4, QPS 0.32, N32 | PD/V 39.220s | PV/D 31/32 | PV/D의 원시 I 통과는 작은 개발 표본의 결과다. |
| M1 3GPU, Beam4/K4, QPS 2.50, N64 | Agg DP3 13.111s | 2PV/1D 및 P/D/V 64/64 | Agg는 47/64개를 공동 I에서 통과했다. |
| M1 2GPU, AIME Beam4/K4, QPS 1.20, N64 | Agg DP2 18.411s | PV/D 64/64 | Agg는 공동 I에서 25/64개를 통과했다. |

마지막 M5의 분리한 N128 Calibration에서는 PD/V의 공동 I가 119/128이었다.
PV/D의 공동 I는 117/128이었다.
두 배치 모두 R의 120초 검증을 128/128개 충족했지만 I는 충족하지 못했다.
작은 개발 표본의 I 통과가 독립 Profile의 선택을 보장하지 않았다.

M1의 첫 2GPU Core Calibration은 R에 PD/V를 고정했다.
이 Profile의 I는 보류했다.
PV/D의 선택을 합리화하려고 I 문턱을 낮추지 않았다.
추가 임시 SLO를 이 결과에 맞추어 만들지 않았다.

집계 경계 및 다른 배치의 수치는 [2GPU 개발 대조](pdv_static_two_gpu_architecture_summary.md)와 [Queue Profile](pdv_static_queue_profiling_summary.md)에 있다.
3GPU의 같은 QPS 대조는 [3GPU 개발 대조](pdv_static_three_gpu_architecture_summary.md)에 있다.
