# 배치 기준선의 실패 원인

## 이전 측정의 재해석

이 표는 [이전 Native 결과](pdv_dense_motivation_final_summary.md)의 재분류다.
새 Method 성능이 아니다.
동일한 41개 적격 Reasoning 셀에서 Phase Cost의 중앙 Regret은 1.68%였다.
제한 Replay를 추가한 경우 1.67%였다.
최대 Regret은 두 경우 모두 100%였다.
적격 배치가 있었는데 놓친 경우는 각각 5개 및 2개였다.

| 사례 | Phase Cost 선택 | 기존 결과에서 확인한 이유 |
|---|---|---|
| M1, 2GPU, QPS 2.5, 간격 1, R1 | Agg DP2 | 30초 내 유효 검증 113/128건. JIT 경고 0건. PD/V는 적격이었다. |
| M1, 3GPU, QPS 2.5, 간격 1, R1 | Agg DP3 | 30초 내 123/128건. 측정 중 JIT 경고 12건으로 제외했다. |
| M1, 3GPU, QPS 4, 간격 1, R1 | Agg DP3 | 30초 내 115/128건. JIT 경고 0건. 최소 90%를 충족하지 못했다. |
| M1, 3GPU, QPS 0.75, 간격 1, R3 | Agg DP3 | 30초 내 128/128건. 측정 중 JIT 경고 1건으로 제외했다. |
| M3, 2GPU, QPS 0.75, 간격 1, R1 | Agg DP2 | 측정 중 JIT 경고 8건으로 제외했다. |

제한 Replay도 첫 M1 2GPU 셀에서 Agg DP2를 선택했다.
두 번째 놓친 셀은 QPS 0.75의 M1 3GPU에서 Hybrid를 선택했다.
그 Hybrid는 128/128건의 Deadline을 통과했다.
JIT 경고 8건이 적격 판정을 막았다.
이 실패를 모두 검증 용량 모델의 결함으로 분류하지 않는다.
이번 연구는 Warm-up을 똑같이 확인하고 Observer 부적격 기록을 따로 남긴다.

기존 QPS 4의 3GPU·N512 대조에서는 첫 128건에서 Hybrid가 빨랐다.
마지막 128건에서는 Agg가 빨랐다.
세 독립 시작에서 방향이 같았다.
하나의 장기 Trace는 같은 128개 고유 문제를 네 번 포함했다.
기존 Hybrid의 Native V Queue 평균은 시작별로 2,605–4,114 ms/Sequence였다.
이 조건에서 두 배치 모두 30초 적격 기준에 실패했다.
이 결과는 짧은 부하 순위가 긴 부하에 유지되지 않을 수 있음을 보여준다.
지속 가능 최대 용량을 보여주지는 않는다.

## 공식 선행연구와 대조 구현

[TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)는 SLO에 맞는 Phase별 Batch 규모를 찾는다.
용량과 작업 시간으로 Worker를 먼저 배분한다.
정해진 템플릿에서 Phase를 병합한 뒤 같은 역사 Trace를 실행한다.
[공식 저장소](https://github.com/dongxianzhe/triinfer)는 2026년 12월 6일 확인 시 README와 License만 제공했다.
이번 대조는 `TriInfer-style Adaptation`이다.
예산 2 GPU에서는 세 양의 자원 할당이 불가능하므로 병합 템플릿에서 직접 반올림한다.
Agg 및 PD/V까지 포함하는 것은 PDV 비교를 위한 확장이다.
기준선은 SLO 조건을 포함한 Native Batch Curve, 메모리 검사 및 제약된 Calibration Replay를 사용한다.

### FastTTS 코드 호환성

[공식 FastTTS Revision](https://github.com/ihc-fan-lab/FastTTS/tree/1c01d54efe41d9b503895385fdbe08393fa2c513)을 고정했다.
공개 환경의 Pin은 vLLM 0.9.2와 Torch 2.7.0이다.
공개 Scheduler는 `vllm.core.scheduler`를 Import한다.
실험의 Native vLLM 0.32.0에는 그 경로가 없다.
기존 Native 환경을 수정하지 않았다.
별도 Python 3.11.13 환경에서 공식 Scheduler와 FastTTS를 Import했다.
공식 Scoring Dispatcher는 이번 주 7B PRM을 지원하지 않는다.
지원하는 Math-Shepherd 7B와 같은 8B Generator의 Library 진단을 등록했다.
이 진단에는 별도 Runtime, Verifier, 요청 경계가 있다.
최종 Native Online 배치의 인과 비교에 넣지 않는다.

공식 Library의 Speculation OFF와 ON을 H100 1대에서 실행했다.
Generator는 Qwen3-8B BF16이다.
Verifier는 [Math-Shepherd 7B 고정 Revision](https://huggingface.co/peiyi9979/math-shepherd-mistral-7b-prm/tree/45dc0a3c9ec699b645085c098ed38dc99fba4617)이다.
세 대조 모두 같은 보정 문제 8개를 사용했다.
각 OFF 또는 ON Arm은 서버 프로세스를 다시 시작했다.

| 대조 순서 | 평균 Wall OFF | 평균 Wall ON | 정답 OFF → ON | ON Extension 장부 |
|---|---:|---:|---:|---:|
| 초기 OFF → ON | 9.598 s | 8.749 s | 3/8 → 3/8 | 첫 Round만 저장 |
| 전체 장부 OFF → ON | 9.457 s | 8.057 s | 3/8 → 4/8 | 6,436 Tokens |
| 전체 장부 ON → OFF | 9.548 s | 8.782 s | 3/8 → 4/8 | 7,673 Tokens |

전체 장부를 보존한 두 OFF Arm의 Extension은 각각 0 Tokens였다.
ON이 Extension 기능을 사용했음을 확인했다.
두 번째 대조부터 `search()`로 전체 Round 장부를 저장했다.
세 대조 모두 `DIAGNOSTIC_UPSTREAM_LIBRARY_PROBE_NOT_ONLINE`이다.
순차 Library 호출에는 Open-loop 사용자 도착이 없다.
8문제의 반복은 새 독립 문제 24개가 아니다.
이 결과로 Native Placement의 이득이나 품질 비열등성을 주장하지 않는다.
집계는 `review/fasttts_official_diagnostic.json`이다.

[FastTTS](https://arxiv.org/abs/2509.00195)는 Search 실행 순서, Speculation과 모델 메모리를 다룬다.
[SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong)는 검증 결과를 기다리는 동안 Search를 추측 실행한다.
[SpecScale](https://arxiv.org/html/2609.39334v1)은 Early Pruning, 중복 계산 제거 및 지연 검증을 결합한다.
2026년 12월 6일 기준 논문 및 [저자 공개 페이지](https://jinujeong.github.io/)에서 해당 Artifact를 확인하지 못했다.
원본을 실행하거나 논문의 Speedup을 이 실험 수치에 합치지 않는다.
[Dyserve v2](https://arxiv.org/html/2607.02942v2)는 Workflow 노드의 모델, 검증 정책 및 Serving Backend를 함께 선택한다.
모델과 검증 정책이 달라질 수 있는 문제다.
[Sherlock Algorithm 1](https://arxiv.org/html/2511.00330v1#S5)은 주어진 검증 예산에서 어느 Workflow 노드를 검증할지 선택한다.
이때 Placement는 P/D/V Worker의 물리 GPU 배치를 뜻하지 않는다.
[ORACLE §4.2](https://arxiv.org/html/2607.22465v4#S4.SS2)는 완료된 프로그램의 검증 결과로 이후 프로그램의 Routing을 갱신한다.
이번 Beam에서 같은 요청의 다음 분기를 막는 검증과는 의존 범위가 다르다.
[Evolving Infra](https://arxiv.org/html/2611.12304v1)는 Workload 혼합에 따라 P/D 비율과 KV 관리를 조정한다.
별도 검증 모델을 고정한 P/D/V Worker 비율 비교는 그 논문의 평가 범위가 아니다.
[EAServe](https://arxiv.org/abs/2609.31551)는 단계 용량에 따라 모달 Phase 배치와 실행 설정을 고른다.
따라서 단계 분리, 배치 탐색 또는 큐를 쓰는 것 자체가 신규 기여는 아니다.
같은 Search에서 끝까지 받은 검증 작업과 용량 부족으로 지연된 작업을 분리하는 검증이 필요하다.

## 새 실험에서 먼저 확인할 반례

같은 Arrival과 후보 예산에서 BoN4와 Beam4의 생성량 및 후보 점수화 순위가 다를 수 있다.
초기 Native 실행에서 같은 7B PRM은 BoN4에 요청당 후보 4개를 평가했다.
Beam4의 첫 저부하 Arm에서는 요청당 평균 54.35개를 평가했다.
두 Arm은 Offered QPS가 다르므로 이 수치로 Placement 우위를 판단하지 않는다.
2GPU 및 3/4GPU의 짧고 긴 비교는 각각 공통 도착 Trace를 사용한다.

첫 비용 모델의 CPU 점검에서는 8GPU에 Generator를 하나만 배치하는 예측도 나왔다.
이 모델의 Native 보정은 2GPU에 집중해 있었다.
해당 선택은 실측 결과가 아니다.
새 예산에서 Queue와 용량을 무시하고 회귀의 적격 예측만 믿을 수 없는 반례다.
장시간 주입에 대한 별도 위험 검사를 개발 대조로 추가했다.
실제 Held-out 오선택과 잘못된 Pruning을 다시 확인하기 전에는 채택하지 않는다.

## 14B·4GPU의 유한 부하에서 지표 순위가 달라짐

M3의 Beam4를 GPU 4–7에서 64건씩 실행했다.
이 표는 `MEASURED_ONLINE / CALIBRATION`이다.
같은 검증 간격의 Arm은 동일한 QPS 4.00과 같은 Arrival Trace를 사용했다.
Beam의 완료 Arm 7개는 모두 Shape JIT Gate를 통과했다.
각 Arm은 Native 시작 1회다.

| Beam 검증 간격 | Agg Final p95 | 가장 낮은 Final p95 | Agg 60초 완료 Goodput | 가장 높은 60초 완료 Goodput |
|---:|---:|---|---:|---|
| 1 | 32.189 s | 2PV/2D, 25.218 s | 1.3983답/s | 3PD/1V, 1.4548답/s |
| 4 | 23.247 s | 2PV/2D, 17.414 s | 1.7416답/s | 3PD/1V, 1.7976답/s |

2PV/2D는 두 셀에서 Agg보다 Final p95가 각각 21.65%, 25.09% 짧았다.
완료 Goodput의 가장 좋은 배치는 3PD/1V였다.
해당 배치의 Goodput 증가는 각각 4.04%, 3.22%였다.
두 목적함수의 순위를 섞지 않는다.
N64 결과로 지속 가능 용량을 선언하지 않는다.

초기 2P/2DV는 Loopback Port 25880을 예약할 때 `Address already in use`로 끝났다.
모델 Weight 적재 전 실패했다.
이 실패를 메모리 부족이나 서비스 성능 실패로 해석하지 않는다.
같은 GPU, Policy 및 Seed로 다른 Port의 재실행을 등록했다.
최종 비교의 HTTP 및 NIXL Port를 물리 Scope별로 분리한다.
BoN4는 완료 Arm 7개 중 5개가 Shape JIT Gate에 실패했다.
대표 5개 배치의 같은 요청에 Warm-up 64건을 쓰는 대조를 추가했다.
원본은 `m3_cal_screen_4g`, 집계는 `review/m3_screen_intensity_1914/runs.json`이다.

2P/2DV는 Port 2050에서 다시 시작했다.
QPS 4의 Beam 두 Arm은 각각 64/64건의 유효 검증을 완료했다.
간격 1의 Final p95는 36.214 s였고 60초 완료 Goodput은 1.1848답/s였다.
간격 4의 값은 25.025 s와 1.5866답/s였다.
두 Arm을 포함해도 표의 최저 지연 및 최대 Goodput 배치는 바뀌지 않는다.
재실행의 BoN4는 측정 중 JIT가 발생했다.
이 Arm은 여전히 적격 기준선이 아니다.
재실행 원본은 `m3_cal_retry_partial_4g`다.

## M1·3GPU: 전체 Token p99와 요청별 Decode 기준의 차이

GPU 0–2의 같은 Arrival Trace에서 M1 Beam4를 배치별 64건 실행했다.
아래 행은 Warm-up과 Shape JIT 기준을 통과했다.
각 배치의 Native 시작은 한 번이다.

| QPS | 검증 간격 | 배치 | Final p95 | TBT p99 | Interactive 전체 통과 |
|---:|---:|---|---:|---:|---:|
| 2.50 | 1 | Agg DP3 | 17.911 s | 32.268 ms | 5/64 |
| 2.50 | 1 | 2PD/1V | 16.773 s | 22.688 ms | 64/64 |
| 4.00 | 1 | Agg DP3 | 19.626 s | 40.418 ms | 0/64 |
| 4.00 | 1 | 2PD/1V | 16.601 s | 24.047 ms | 10/64 |
| 4.00 | 4 | Agg DP3 | 15.249 s | 22.767 ms | 58/64 |
| 4.00 | 4 | 2PD/1V | 14.415 s | 20.930 ms | 64/64 |

QPS 4.00·간격 1의 Hybrid는 Agg보다 Final p95가 15.41% 낮았다.
30초 완료 Goodput은 1.8311에서 1.8810답/s로 늘었다.
같은 Hybrid의 TBT p99 24.047 ms는 요청별 34 ms 기준 통과를 보장하지 않았다.
모든 양의 Token Gap을 검사한 Interactive 통과율은 10/64다.
낮은 TBT p99만을 적격 판정에 쓰지 않는다.

QPS 4.00의 Hybrid에서 간격 1과 4의 요청당 평균 V 후보는 54.547개와 6.969개였다.
요청당 평균 D 생성량도 1,748.969에서 1,031.625 Tokens로 바뀌었다.
검증 간격 변경은 검색 정책 변경이다.
그 차이를 배치의 개선으로 보지 않는다.
원본은 `m1_cal_screen_3g`다.
집계는 `review/m1_screen3_2007/runs.json`이다.
