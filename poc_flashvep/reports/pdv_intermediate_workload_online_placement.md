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

## 512건의 V-light 반례

GPU 2와 3의 BoN4, 2.50 req/s, 고유 문제 192개다. 고정 도착 Trace의 512건 가운데 반복 문제는 새 품질 표본으로 세지 않았다. Agg V Pool과 PD/V 모두 512/512건을 유효하게 검증했다. 모두 30초 이내다. 관측 내부 창은 두 Arm에서 `STABLE_OBSERVED`였다. 지속 가능한 최대 용량이라는 뜻은 아니다.

| 배치 | Final p95 (s) | 30초 정답 Verified Goodput (답/s) | 정답 요청 | 내부 Decode 통과 | Host V |
|---|---:|---:|---:|---:|---:|
| Agg V Pool | 14.367 | 1.8810 | 403/512 | 291/512 | 2.55% |
| PD/V | 15.209 | 1.8570 | 400/512 | 427/512 | 1.52% |

PD/V의 요청 p95는 5.86% 길었다. 정답 Goodput은 1.28% 낮았다. 고유 문제 단위로 평균한 Paired 정확도 차이는 −0.61%p [95% CI −2.08, +1.04]%p다. 이 비교의 −3%p 비열등성 기준을 충족했다. PD/V는 내부 Decode를 더 많이 보호했으나 95% 요구는 충족하지 못했다. 따라서 같은 서비스 목표에서 V 전용 GPU가 항상 이득이 아니다. 하나의 독립 시작 비교다. 작은 성능 차이의 반복 신뢰구간은 없다.

Agg Affinity의 BoN은 측정 중 Shape JIT로 부적격이다. 가장 강한 자격 기준선인 같은 상주 모델의 V Pool과 비교했다. 원본은 `pdvi_m1_logical_heldlong_s1`이다. 비교 파일은 `review/bon4_held512_pair_1907.json`이다.

## 같은 부하의 Beam4 장기 대조

동일 GPU 2–3, 2.50 req/s, 동일 고유 문제와 도착 Trace에서 Beam4를 실행했다. 측정한 세 Arm은 준비 및 측정 중 JIT 기준을 통과했다. 같은 기본 검색과 검증 예산을 썼다.

| 배치 | Final p95 (s) | 30초 유효 검증 | 30초 정답 Verified Goodput (답/s) | 정답 요청 | 내부 Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg Affinity | 35.178 | 457/512 | 1.693 | 391/512 | 0/512 |
| Agg V Pool | 36.370 | 460/512 | 1.750 | 396/512 | 1/512 |
| PD/V | 20.848 | 512/512 | 1.820 | 391/512 | 137/512 |

PD/V의 Final p95는 Agg V Pool보다 42.68% 짧았다. 30초 정답 Verified Goodput은 4.01% 높았다. Paired 정확도 차이는 −1.48%p [95% CI −3.82, +0.78]%p다. 이 한 시작에서 가장 강한 상대인 V Pool 대비 비열등성을 충족하지 못했다. Affinity와 비교하면 p95는 40.73% 짧았다. 30초 정답 Goodput은 7.52% 높았다. Paired 정확도 차이는 −0.17%p [95% CI −2.69, +2.43]%p다.

BoN4와 Beam4는 같은 GPU 예산 및 같은 QPS에서 서로 다른 p95 순위를 보였다. 두 정책의 정확도를 동일하다고 가정하지 않는다. PD/V는 Beam4의 30초 완료 기준을 충족했다. 기존 Interactive Decode 95% 기준은 세 Arm 중 아무도 충족하지 않았다.

PD/V와 Agg V Pool의 실제 생성량은 요청당 1,812.63 및 1,802.87토큰이었다. V 후보는 54.97개로 비슷했다. V 입력은 각각 13,362.40 및 13,338.44토큰이었다. PD/V의 노출 PD 시간은 8.144초였다. Pool의 경우 13.971초였다. 노출 V 시간은 각각 1.426초와 2.042초였다. 임계 경로 차이의 대부분이 PD 구간에 있었다. 물리 CUDA 시간으로 분리한 인과 분해는 아니다.

Native에서 Sequence당 V Queue 평균은 전용 V가 33.711 ms, Pool이 23.137 ms였다. 전용 V의 이득을 더 짧은 V Queue만으로 설명할 수 없다. 내부 관측 창의 미완료 V RPC는 전용 V 6→8→3건, Pool 6→6→7건이었다. 세 Arm은 모두 `STABLE_OBSERVED`였다. 이 부하에서 지속적인 V 대기 누적을 확인하지 못했다.

이 값은 `review/beam4_held512_s1_1912.json`에 있다. 첫 시작의 효과가 봉인한 반복 조건을 충족했다. 새 독립 시작 두 건을 `design/m1_logical_heldlong_repeat_protocol.json`에 따라 등록했다. 첫 시작만으로 신규 Method나 최종 승격을 주장하지 않는다.

GPU 6–7의 반복에서는 PD/V의 p95가 20.379초였다. 두 Agg Arm에서는 Pool 35.886초 및 Affinity 36.333초였다. 30초 정답 Verified Goodput은 각각 1.850, 1.762, 1.736 답/s였다. PD/V는 512/512건을 30초 안에 검증했다. Pool은 463/512건, Affinity는 459/512건이었다. 같은 192개 문제의 Pool 대비 정확도 차이는 −0.43%p [95% CI −2.52, +1.74]%p였다. 해당 시작은 비열등성 기준을 충족했다. 서로 다른 GPU에서 실행했으나 각 시작의 배치 쌍은 같은 GPU를 사용했다. 원본은 `pdvi_m1_logical_heldlong_s3`이며 분석은 `review/beam4_held512_s3_2009.json`이다.

### 세 독립 시작: 튜닝한 Agg V Pool 대비 PD/V

| 시작의 GPU | Final p95: Pool → PD/V | 30초 유효 검증: Pool → PD/V | 30초 정답 Goodput: Pool → PD/V | 내부 Decode: Pool → PD/V |
|---|---:|---:|---:|---:|
| 2–3 | 36.370 → 20.848 s | 460 → 512 / 512 | 1.750 → 1.820 답/s | 1 → 137 / 512 |
| 0–1 | 35.355 → 21.495 s | 469 → 512 / 512 | 1.767 → 1.871 답/s | 0 → 120 / 512 |
| 6–7 | 35.886 → 20.379 s | 463 → 512 / 512 | 1.762 → 1.850 답/s | 1 → 84 / 512 |

512건짜리 독립 시작 세 번에서 모두 Final p95가 감소했다. PD/V와 Pool의 p95 비율 중앙값은 0.573이었다. 평균 비율의 서버 시작 Bootstrap 95% CI는 [0.568, 0.608]이었다. 각 시작의 비율은 0.573, 0.608, 0.568이었다. 표본은 세 쌍이다. 이 CI를 운영 Tail의 발생 확률로 해석하지 않는다.

30초 정답 Goodput 비율 중앙값은 1.050이었다. 평균 비율의 서버 시작 Bootstrap 95% CI는 [1.040, 1.059]였다. 사전 성능 목표 중 p95 감소 15%를 충족했다. 30초 정답 Goodput 증가 10% 목표는 충족하지 않았다. 기존 Interactive Decode 95%도 충족하지 않았다.

고유 문제 192개마다 시작별 정확도 차이를 먼저 평균했다. Paired 전체 정확도 차이는 −0.38%p [95% CI −1.56, +0.84]%p였다. −3%p 비열등성 경계를 충족했다. 세 시작을 576개 고유 문제로 세지 않았다. 이는 현재 Beam4, 2.50 req/s, 이 모델 및 배치의 결과다. 다른 Search, 물리 V 비중, 적응형 배치 선택기의 결과로 일반화하지 않는다. 분석은 `review/beam4_held512_vs_pool_all3_2028.json`이다.

같은 세 시작의 Agg Affinity 대비 p95 개선 중앙값은 40.73%다. 30초 정답 Goodput 개선 중앙값은 7.05%다. 품질 차이는 +0.17%p [95% CI −1.19, +1.56]%p였다. 두 Aggregated 경로보다 같은 Search의 PD/V가 낮은 p95를 보였다. 비교는 `review/beam4_held512_vs_affinity_all3_2034.json`에 있다.

## 동일 부하의 네 2GPU 배치

GPU 0–1, Semantic Beam8, 검증 간격 1, 1.95 req/s의 N512 개발 추적이다. 같은 도착과 문제를 사용했다. 네 배치의 준비 및 측정 중 JIT 조건을 통과했다. 이 대조는 Subset에서 새 배치 효과를 탐색한다. 독립 Held-out이 아니다.

| 배치 | Final p95 (s) | 30초 유효 검증 | 30초 정답 Goodput (답/s) | 내부 Decode 통과 | Host V | 관측 부하 |
|---|---:|---:|---:|---:|---:|---|
| Agg DP2 | 25.111 | 509/512 | 1.267 | 0/512 | 13.98% | Stable observed |
| PD/V | 15.877 | 512/512 | 1.262 | 21/512 | 12.92% | Stable observed |
| P/DV | 148.258 | 46/512 | 0.105 | 0/512 | 3.72% | Unstable observed |
| PV/D | 18.938 | 512/512 | 1.246 | 282/512 | 29.12% | Stable observed |

PD/V 및 PV/D의 p95는 각각 Agg보다 36.77%, 24.58% 낮았다. 30초 정답 Goodput은 둘 다 Agg보다 소폭 낮았다. 같은 문제의 Paired 정확도 CI는 각각 [−2.54, +3.13]%p 및 [−2.15, +1.56]%p였다. 두 Arm이 이 개발 시작의 비열등 경계를 통과했다. PV/D가 내부 Decode Tail을 더 보호했다. 어느 Arm도 95% Interactive Decode 기준을 충족하지 못했다.

P/DV와 PV/D의 요청당 G 생성량은 각각 2,065.22 및 2,059.39토큰이었다. V 후보는 62.93개와 62.94개였다. 최종 작업량은 비슷해도 제안 부하 중 실제 실행량은 달랐다. 가운데 61.15초 창에서 P/DV는 V 후보 5,288개를 제출했다. PV/D는 7,743개를 제출했다. 같은 창에서 사용자 미완료 수는 P/DV 107→157건, PV/D 25→19건이었다. P/DV의 미완료 V RPC 수는 오히려 9→3건으로 줄었다. 앞 단계의 지연이 후속 검증 도착을 줄일 수 있다는 사례다.

Native D Sequence Queue 평균은 P/DV 5,046.037 ms, PV/D 18.975 ms였다. 네 배치에서 Native Preemption은 0회였다. P/DV에서 HTTP 연결 오류 두 건과 서버 연결 종료 세 건이 있었다. 507/512건은 검증을 마쳤다. 두 Split 배치의 수신 NIXL 바이트는 418.34 GiB와 410.20 GiB였다. 전송당 Wall 평균은 13.449 ms와 7.540 ms였다. 전송 실패는 둘 다 0회였다. D Queue의 원인을 HBM 경쟁 하나로 단정하지 않는다.

작은 Host V 비중을 사용해 P/DV가 잘 감당했다고 볼 수 없다. V보다 앞선 D가 병목이었고 사용자 대기가 쌓였다. 다음 선택기 연구에는 V 신호에 더해 D 및 User Queue를 유지한다. 원본은 `pdvi_m1_scoring_sustain_cal_s1`과 `review/scoring_2g4lay_n512_1931.json`이다.

같은 연속 실행을 64번째 Arrival 직후에서 잘라 다시 읽었다. Drain 결과나 이후 Token을 사용하지 않았다. P/DV의 미완료 D RPC는 124건, V RPC는 4건이었다. 같은 시각의 PV/D는 각각 37건과 4건이었다. 두 배치 모두 이미 평가할 수 있었던 첫 6건이 30초를 지켰다. 128건 시점의 미완료 D/V RPC는 P/DV 248/1건, PV/D 54/11건이었다. 작은 V 대기와 소수의 제시간 완료만으로 선별하면 앞 단계의 위험을 놓칠 수 있다. `OFFLINE_PREFIX_PROJECTION`이며 Live Adaptive 선택이나 짧은 개별 재실행이 아니다. `review/masked_queue_early_prefix_1938.json`에 시점별 수가 있다.

## 독립 V 라우팅에 Batching을 추가한 대조

같은 2GPU Agg에 두 V 엔진을 유지했다. Pool 라우팅의 Coordinator에 검증 그룹 병합을 켰다. 설정은 입력 토큰 2,048개 및 타이머 2 ms다. 2 ms는 타이머 설정이다. CPU Scheduling부터 실제 HTTP 제출까지의 총 기다림을 보장하지 않는다.

| Search | QPS | V Pool | Final p95 (s) | 30초 정답 Verified Goodput (답/s) | V 그룹 / 실제 1차 V HTTP |
|---|---:|---|---:|---:|---:|
| Beam4 | 2.80 | 원래 | 28.816 | 1.207 | 571 / 571 |
| Beam4 | 2.80 | 병합 | 27.817 | 1.190 | 570 / 563 |
| BoN4 | 2.50 | 원래 | 13.964 | 1.302 | 64 / 64 |
| BoN4 | 2.50 | 병합 | 13.666 | 1.291 | 64 / 64 |

각 Arm은 고유 문제 64개다. 모두 검증을 완료했다. Beam4에는 병합된 논리 그룹이 14개 있었다. 570개 그룹 가운데 일부만 한 HTTP 호출을 공유했다. 실제 Coordinator 제출 대기 p95는 6.230 ms였다. BoN4는 그룹 병합이 없었고 실제 제출 대기 p95는 3.050 ms였다.

두 Search에서 지연이 약간 줄었으나 정답 Goodput은 높아지지 않았다. 같은 문제의 정확도 차이는 Beam4 −1.56%p [−4.69, 0.00]%p, BoN4 0.00%p [−4.69, +4.69]%p였다. −3%p 비열등성을 확보하지 못했다. 같은 시작의 제어 대조다. 단독 Closed-wave에서 큰 배치가 효율적이었다는 결과를 실제 Search에서 그대로 얻지 못했다. 측정한 짧은 병합 정책에 한정한다.

원본은 `pdvi_m1_batched_pool_s1`이다. Host RPC 수와 대기 시각의 비교는 `review/bounded_pool_control_1908.json`에 있다.

## 3GPU의 Agg, Hybrid, Full PDV

GPU 4–6의 Beam8 개발 대조다. Qwen3-8B와 7B Scoring PRM을 사용했다. 같은 QPS의 세 Arm마다 동일 문제 128개와 동일 도착을 사용했다. 모든 Arm이 준비 기준을 통과했다. 모두 128/128건을 30초 안에 검증했다.

| QPS | 배치 | Final p95 (s) | 30초 정답 Goodput (답/s) | 정답 | 내부 Decode 통과 | Host V |
|---:|---|---:|---:|---:|---:|---:|
| 1.65 | Agg DP3 | 16.281 | 0.935 | 82/128 | 10/128 | 12.95% |
| 1.65 | 2PD/1V | 13.745 | 0.996 | 86/128 | 46/128 | 12.17% |
| 1.65 | Full PDV | 14.718 | 0.928 | 81/128 | 100/128 | 10.40% |
| 2.65 | Agg DP3 | 21.646 | 1.381 | 83/128 | 0/128 | 14.41% |
| 2.65 | 2PD/1V | 15.151 | 1.445 | 85/128 | 16/128 | 20.50% |
| 2.65 | Full PDV | 19.076 | 1.363 | 83/128 | 15/128 | 18.45% |

2PD/1V는 Agg보다 p95를 각각 15.57%와 30.01% 줄였다. 30초 정답 Goodput은 각각 6.53%와 4.63% 높았다. 같은 문제의 Paired 정확도 차이 하한은 각각 0.00%p와 −2.34%p였다. 두 조건 모두 이 개발 비교의 −3%p 경계를 통과했다.

Full PDV는 낮은 부하에서 Decode 통과 건수가 가장 많았다. 두 조건의 p95와 30초 정답 Goodput은 2PD/1V보다 불리했다. 95% Interactive Decode 기준을 충족한 배치는 없다. 이 조건에서 Full PDV를 공통 최선이라고 볼 수 없다. 역사적 TriInfer-style 선택도 2PD/1V였다. 이번 개발 결과는 고정 Hybrid의 이득이다. 새 선택기의 추가 기여를 증명하지 않는다.

원본은 `pdvi_m1_3g_placement_cal_s1`이다. `review/m1_3g_placements_1939.json`에 같은 QPS의 Paired 비교를 저장했다. 두 QPS는 하나의 서버 시작에서 측정한 다른 부하다.

## 기준선 및 승격 규칙

각 Physical Placement는 기존 Calibration의 동일 Native 설정을 우선 사용한다. 이전 [TriInfer-style Adaptation 구현](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/pdv_capacity_aware_placement/optimizer.py)은 Native Phase Capacity, 메모리 필터, Template 및 Calibration Replay로 후보를 선택한다. 원본 TriInfer를 그대로 실행한 결과와 구분한다. 이 역사적 선택기는 Scoring PRM의 2GPU Beam8에서 PD/V를, 3GPU Beam8에서 2PD/1V를 선택했다. 여기서는 이 배치를 약한 Agg와만 비교하지 않는다. 4GPU의 고정 Hybrid 기준선은 2PD/2V다.

Affinity와 Pool의 차이는 같은 모델 상주에서의 논리 라우팅 대조다. 한 G와 한 V를 활성화하여 같은 GPU 및 다른 GPU에 놓는 상주 대조는 별도다. Coordinator Batcher를 켜는 Arm에서는 물리 HTTP 호출과 논리 검증 그룹을 따로 세어야 한다.

실측은 외부 루트의 `pdvi_m1_logical_s1/`에 있다. 분석은 `review/overview_1745.json`, `review/beam_near_64_vs_affinity.json`, `review/beam_near_64_vs_pool.json`에 있다. 단일 시작의 p95 비율에 서버 간 반복 CI를 붙이지 않는다.
