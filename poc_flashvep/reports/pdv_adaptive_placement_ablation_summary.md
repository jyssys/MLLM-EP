# PDV Method II: Ablation 및 Verifier 일반화

## 비교할 효과

Joint Demand만 적용한 예측과 Replay를 포함한 선택을 분리한다.
이전 A1과 새 D4를 비교할 때는 같은 관측 규칙 및 GPU 예산을 사용한다.
일반 마감 관측, 사용자 Queue, 사용자 Queue와 V, Burst 추가를 차례로 비교한다.
모든 Profile에서 미래 답변, 점수와 장기 Queue는 입력으로 사용하지 않는다.
이 문서에서 개발 및 Final 표를 합치지 않는다.

## 새로운 Mixed 개발 대조

M1에서 25% BoN과 75% Beam을 사용했다.
계획 부하는 3.85 req/s이며 N512 도착선을 공유했다.
네 배치가 Warm-up과 JIT Gate를 통과했다.

| 3GPU 배치 | Final p95 | 30초 완료 | 전체 검증 완료 | 관측된 안정성 |
|---|---:|---:|---:|---|
| Agg DP3 | 26.419 s | 501/512 | 512/512 | CAPACITY_UNCERTAIN |
| 2PD/1V | 19.879 s | 512/512 | 512/512 | CAPACITY_UNCERTAIN |
| 1PD/2V | 60.591 s | 214/512 | 511/512 | UNSTABLE_OBSERVED |
| Full 1P/1D/1V | 45.800 s | 283/512 | 512/512 | UNSTABLE_OBSERVED |

같은 GPU 수에서 V Replica를 늘리고 PD Replica를 줄인 배치는 적격을 유지하지 못했다.
또한 이번 N512에서 2PD/1V의 Deadline 이득은 확인했지만, 지속 가능한 최대 QPS는 확인하지 않았다.

## M2의 Generative Verifier

Qwen3-8B와 ThinkPRM-14B를 사용했다.
TTS는 BoN2였다. QPS 0.30의 64개 개발 요청을 두 H100에서 비교했다.
두 배치는 같은 문제, Search, Critique 한도와 Verdict 설정을 사용했다.
둘 다 Warm-up 및 측정 JIT 검사를 통과했다.

| 2GPU 배치 | Final p95 | 180초 완료 | 정답 | Critique tokens/request | V Host 지연 비중 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 110.100 s | 64/64 | 53/64 | 2,764.56 | 78.89% |
| PD/V | 58.473 s | 64/64 | 54/64 | 2,597.75 | 82.74% |

PD/V의 Final p95는 46.89% 낮았다.
같은 64개 고유 문제의 정확도 차이는 +1.56%p [−4.69, +7.81]%p다.
사전 −3%p 비열등성은 입증하지 못했다.
이는 배치 효과의 개발 증거다. 새 선택기의 성능 또는 품질 보존의 확정 결과는 아니다.

독립 DAG 회계에서 평균 노출 V 시간은 40.743 s에서 21.688 s로 줄었다.
PD 평균은 10.886 s에서 4.512 s로 더 큰 비율로 줄었다.
따라서 V의 비중은 오히려 증가했다.
Critique 평균 노출 시간은 40.391 s와 21.465 s였다.
Verdict 시간은 0.351 s와 0.224 s였다.
이 수치는 Host Critical Path다. 물리 GPU 실행 비중이 아니다.
같은 정책에서도 실제 Critique 토큰 수가 달랐다.
차이의 전체 원인을 순수 GPU 간섭으로 해석하지 않는다.

고정 D4 Forecast는 두 배치를 모두 부적격으로 예측했다.
이 N64에서는 둘 다 180초 완료율 90%를 충족했다.
짧은 완료와 지속 부하의 적격은 다르다.
별도의 긴 M2 도착선을 등록한 이유다.

출처는 `review/dev_3g_mixed_p1/runs.json`, `review/m2_generative_transfer/runs.json`,
`review/m2_transfer_host_path_audit.json`, `review/m2_generative_transfer_forecast.json`이다.
