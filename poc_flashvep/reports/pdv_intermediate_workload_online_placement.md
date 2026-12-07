# 동일 GPU 예산의 배치 대조

## 2GPU Native Screening

Qwen3-8B와 Qwen2.5-Math-PRM-7B를 GPU 0과 1에서 실행했다. 각 행은 고유 MATH 문제 64개다. 같은 Search·QPS 조건에서는 입력, Seed, 도착 Trace, Candidate Budget 및 GPU 집합을 유지했다. 아래는 한 서버 시작 쌍의 개발 결과다.

- Agg Affinity: 각 GPU에 G와 V의 별도 Native 엔진이 있다. G 후보의 Affinity를 V 선택에 사용한다.
- Agg V Pool: 모델 상주와 GPU 배치는 Affinity와 같다. Coordinator는 V를 독립 Pool로 라우팅한다.
- PD/V: 한 GPU에 PD, 다른 GPU에 V를 둔다. Agg의 모델 복제 수와 다르다.
- 한 Native Scheduler가 서로 다른 G/V Weight를 동시에 처리하는 구현은 `NOT_RUN`이다. Agg 자체를 단일 통합 엔진이라고 부르지 않는다.

| Search | QPS | 배치 | 최종 p95 (s) | 30초 유효 검증 | 30초 정답 Verified Goodput (답/s) | 정답 | 내부 Decode 통과 |
|---|---:|---|---:|---:|---:|---:|---:|
| Beam4 | 1.25 | Agg Affinity | 20.764 | 64/64 | 0.790 | 47/64 | 9/64 |
| Beam4 | 1.25 | Agg V Pool | 21.062 | 64/64 | 0.801 | 47/64 | 3/64 |
| Beam4 | 1.25 | PD/V | 17.626 | 64/64 | 0.829 | 48/64 | 48/64 |
| Beam4 | 2.80 | Agg Affinity | 27.712 | 63/64 | 1.113 | 47/64 | 0/64 |
| Beam4 | 2.80 | Agg V Pool | 29.304 | 61/64 | 1.248 | 51/64 | 0/64 |
| Beam4 | 2.80 | PD/V | 20.643 | 64/64 | 1.251 | 46/64 | 27/64 |
| BoN4 | 1.25 | Agg V Pool | 12.631 | 64/64 | 0.850 | 48/64 | 51/64 |
| BoN4 | 1.25 | PD/V | 12.761 | 64/64 | 0.746 | 46/64 | 64/64 |
| BoN4 | 2.50 | Agg V Pool | 14.400 | 64/64 | 1.264 | 46/64 | 35/64 |
| BoN4 | 2.50 | PD/V | 14.613 | 64/64 | 1.293 | 45/64 | 50/64 |

정답 Verified Goodput의 분자는 30초 이내에 검증이 완료된 정답이다. 분모는 첫 도착부터 마지막 응답까지의 벽시계 시간이다. 기존 Interactive의 내부 Decode 통과 조건은 별도로 계산했다.

Beam 2.80 req/s에서 PD/V는 Agg Affinity보다 p95가 25.51% 낮았다. 30초 정답 Verified Goodput은 12.42% 높았다. Agg V Pool과 비교하면 p95는 29.56% 낮았지만, 해당 Goodput 증가는 0.23%였다. 각각의 정확도 차이는 −1.56%p [−7.81, +3.13]%p 및 −7.81%p [−15.63, −1.56]%p였다. 두 비교 모두 −3%p 비열등성 기준을 통과하지 않았다. 기존 Interactive Decode 통과율 95%도 충족하지 않았다.

따라서 위 Screening은 V의 배치를 고려할 근거다. 전용 V의 자격을 확정하지 않는다. Beam 2.80 req/s에서 Agg V Pool은 PD/V보다 p95가 길고 정답은 많았다. 30초 정답 Goodput은 거의 같았다. BoN4에서는 PD/V가 Pool 라우팅의 p95를 개선하지 못했다. Beam과 BoN의 이 비교는 QPS가 다르다. Search 자체의 인과적 순위 전환을 입증하지 않는다.

BoN4 1.25 req/s의 PD/V는 내부 Decode를 64/64건 통과시켰다. 같은 부하의 Agg V Pool은 51/64건이었다. 하지만 같은 비교에서 30초 정답 Verified Goodput은 12.23% 낮았다. 이 차이는 생성기 복제 수가 다른 동일 예산의 비교다. 전용 V가 내부 Decode를 보호해도 서비스 목표에 따라 불리할 수 있다.

BoN의 Agg Affinity 두 Arm은 Shape 자격에 실패했다. 원본은 보존한다. 위 BoN 표는 자격을 통과한 Pool과 PD/V만 비교한다.

## 모델 상주와 활성 엔진 수를 고정한 실행 대조

GPU 4와 5 각각에 G 및 V를 놓았다. 두 모델과 KV 설정을 그대로 유지했다. 항상 G 한 엔진과 V 한 엔진만 실제 요청을 받았다. 같은 GPU에서 실행하거나 GPU를 나눠 실행했다. G 실행 GPU를 4에서 5로 바꿔 양방향을 확인했다. Semantic Beam 4, 1.60 req/s, 동일 MATH 64문제다. 모든 Arm이 준비 기준을 통과했고 64/64건을 검증했다.

| 활성 G → V | Final p95 (s) | 30초 유효 검증 | 30초 정답 Verified Goodput (답/s) | 정답 | TBT p99 (ms) | 내부 Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|
| GPU 4 → GPU 4 | 39.741 | 52/64 | 0.698 | 48/64 | 57.125 | 0/64 |
| GPU 4 → GPU 5 | 18.397 | 64/64 | 0.914 | 45/64 | 23.047 | 44/64 |
| GPU 5 → GPU 5 | 37.991 | 51/64 | 0.634 | 46/64 | 59.707 | 0/64 |
| GPU 5 → GPU 4 | 19.018 | 64/64 | 1.032 | 49/64 | 22.853 | 30/64 |

V의 활성 GPU를 분리하면 p95는 두 방향에서 각각 53.71%, 49.94% 줄었다. 30초 정답 Goodput은 각각 30.95%, 62.78% 늘었다. 이 비교는 모든 상주 모델을 동시에 쓰는 튜닝된 Agg가 아니다. 한 GPU에 실행을 모으던 대조에서 같은 두 번째 GPU로 V 실행을 옮겼다. 따라서 모델 상주 변화 없이 자원 경합에 따른 실제 지연 차이를 보여 준다. 어느 물리 자원이 주원인인지는 이 대조만으로 분리하지 못한다.

두 방향의 동일 문제 결과를 합친 Paired 정확도 차이는 0.00%p [95% CI −5.47, +4.69]%p다. 고유 문제는 64개다. 두 방향을 별도 128문제로 세지 않았다. 비열등성 및 내부 Decode 95% 기준을 확정하지 못했다. 두 방향은 같은 Native 시작의 교차 대조다. 독립 서버 세 번으로 재현한 결과가 아니다.

활성 Worker와 원본은 `pdvi_m1_resident_control_s1`에 있다. 지표와 Paired 비교는 `review/resident_control_1859.json`에 있다.

## 기준선 및 승격 규칙

각 Physical Placement는 기존 Calibration의 동일 Native 설정을 우선 사용한다. 이전 [TriInfer-style Adaptation 구현](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/pdv_capacity_aware_placement/optimizer.py)은 Native Phase Capacity, 메모리 필터, Template 및 Calibration Replay로 후보를 선택한다. 원본 TriInfer를 그대로 실행한 결과와 구분한다. 이 역사적 선택기는 Scoring PRM의 2GPU Beam8에서 PD/V를, 3GPU Beam8에서 2PD/1V를 선택했다. 여기서는 이 배치를 약한 Agg와만 비교하지 않는다. 4GPU의 고정 Hybrid 기준선은 2PD/2V다.

Affinity와 Pool의 차이는 같은 모델 상주에서의 논리 라우팅 대조다. 한 G와 한 V를 활성화하여 같은 GPU 및 다른 GPU에 놓는 상주 대조는 별도다. Coordinator Batcher를 켜는 Arm에서는 물리 HTTP 호출과 논리 검증 그룹을 따로 세어야 한다.

실측은 외부 루트의 `pdvi_m1_logical_s1/`에 있다. 분석은 `review/overview_1745.json`, `review/beam_near_64_vs_affinity.json`, `review/beam_near_64_vs_pool.json`에 있다. 단일 시작의 p95 비율에 서버 간 반복 CI를 붙이지 않는다.
