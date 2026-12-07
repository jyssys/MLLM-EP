# Native 유효 용량과 물리 계측

## 증거의 경계

Native Wave의 완료율과 Queue Window의 유효 처리량은 GPU Kernel Active Time이 아니다.
Wave Rate는 제출한 작업 단위와 Client Clock을 사용한다.
동일 상주의 Wave는 Batch Shape의 영향을 포함한다.
공동 Capacity의 적격성은 지정한 유한 구간에서만 관측한다.
실행 중인 Native 자원 경쟁과 PCIe, NVLink 및 CPU의 영향을 운영 기록에 남긴다.

## 동일 입력 P 물리 대조

GPU 4의 Qwen3-8B와 GPU 5의 Qwen3-14B에 동일 입력을 사용했다.
두 GPU는 H100 SXM 80GB다.
단독 Native Worker에서 Cold Prefix를 처리했다.
다음 두 행은 Clean/Profile/Clean 기준을 통과했다.
Kernel Union은 Wave 안에서 겹친 Kernel 시간을 한 번만 센다.

| 제출 Batch | 평균 입력 Token | 8B Kernel Union p95 | 14B Kernel Union p95 | 14B/8B |
|---:|---:|---:|---:|---:|
| 4 | 856.083 | 77.577 ms | 155.515 ms | 2.005 |
| 16 | 869.670 | 320.809 ms | 610.795 ms | 1.904 |

두 모델의 짧은 입력 조건은 관측 Gate를 통과하지 못했다.
그 수치는 `DIAGNOSTIC`에만 둔다.
다른 입력 길이를 사용한 초기 Host Wave에서 14B의 처리율이 높게 나타났다.
이 수치는 같은 입력의 14B가 더 빠르다는 근거가 아니다.

원본 Receipt는 `m1_physical_cold_p_g4/physical.json`과 `m3_physical_cold_p_g5/physical.json`이다.
GPU나 입력 분포 전체에 비율을 일반화하지 않는다.
통합 Online의 P/D/V 물리 비중도 이 결과로 계산하지 않는다.

## 동일 GPU의 Hot Decode 대조

GPU 3에서 Qwen3-8B와 Qwen3-14B를 각각 단독 Native Worker로 실행했다.
두 모델에 같은 입력 Token 수와 같은 32개 출력 Token을 제공했다.
APC로 정렬된 Hot Prefix 뒤에 남은 Prompt 연산은 포함한다.
따라서 이 대조를 순수 AR Kernel 시간으로 해석하지 않는다.
각 설정에서 Clean, Profile, Clean 순서로 Wave를 6개씩 제출했다.

| 입력 Token | 제출 Batch | 8B Kernel Union p95 | 14B Kernel Union p95 | 14B/8B |
|---:|---:|---:|---:|---:|
| 129 | 4 | 225.527 ms | 377.468 ms | 1.674 |
| 129 | 16 | 231.506 ms | 381.479 ms | 1.648 |
| 513 | 4 | 228.087 ms | 379.827 ms | 1.665 |

위 세 쌍은 두 모델 모두 관측 Gate를 통과했다.
513 Token, Batch 16의 14B Profile HTTP p95는 Clean 기준보다 63.96% 높았다.
해당 14B Kernel 값은 `DIAGNOSTIC`이다.
그 조건의 물리 속도 비율을 보고하지 않는다.
원본은 `m1_physical_hot_d_g3/physical.json` 및 `m3_physical_hot_d_g3/physical.json`이다.
Live Search, NIXL 또는 공동 상주 역할의 시간 비율은 이 대조에서 측정하지 않았다.

## 7B Scoring Verifier

GPU 4의 격리 Native Score Forward를 계측했다.
Long 후보에서 6개 Batch 중 5개가 관측 Gate를 통과했다.
통과한 제출 Batch는 2, 4, 8, 16, 32다.
제출 Batch 8의 평균 후보 입력 길이는 1,368.146 Tokens다.
해당 Kernel Union p95는 255.624 ms다.
Short 후보의 6개 Batch는 모두 관측 Gate를 통과하지 못했다.
그 결과는 `DIAGNOSTIC`이다.
원본 Receipt는 `m1_physical_prm_g4/scoring_profile.json`이다.

## 34B Scoring과 ThinkPRM 물리 대조

Llemma Reward-34B를 H100 GPU 7에서 단독으로 실행했다.
Long 후보의 제출 Batch 1, 2, 4, 8, 16, 32는 모두 관측 Gate를 통과했다.
Batch 8의 평균 입력은 978.156 Tokens다.
이때 Kernel Union p95는 986.803 ms다.
Short 후보는 Batch 32만 통과했다.
7B와 34B의 후보 입력 길이는 일치하지 않는다.
이 결과로 모델 크기에 따른 물리 속도 비율을 계산하지 않는다.

H100 GPU 3에서 Native ThinkPRM-14B의 Critique와 Verdict를 별도로 계측했다.
Critique는 512 토큰으로 고정했다.
각 폭에 동일한 8개 후보를 사용했다.

| 실행 | 제출 폭 | Wave 수 | Kernel Union p95/Wave | Profile HTTP p95 변화 | 관측 자격 |
|---|---:|---:|---:|---:|---|
| Critique | 1 | 8 | 5,951.686 ms | +1.11% | 통과 |
| Critique | 4 | 2 | 6,063.910 ms | +1.14% | 통과 |
| Verdict | 1 | 8 | — | −1.10% | 실패 |
| Verdict | 4 | 2 | 591.638 ms | +0.0012% | 통과 |

Critique의 제출 폭을 1에서 4로 늘렸을 때 Wave p95는 1.89% 길어졌다.
제출 폭은 Native 내부 Batch 크기가 아니다.
폭 4는 Wave 2개뿐이므로 p95는 기술 통계로만 본다.
Verdict 폭 1의 두 Clean 실행 중앙값 차이는 −8.09%였다.
그 조건의 Kernel 수치는 `DIAGNOSTIC`으로만 보존한다.
자연 EOS, 공동 상주 또는 장시간 부하의 처리 용량으로 환산하지 않는다.

원본은 `m5_physical_prm_g7/scoring_profile.json` 및 `m4_physical_think_g3/think_kernel_probe.json`이다.

## M5의 TP2 Agg 상주 대조

GPU 4–7에서 Qwen3-14B와 Llemma Reward-34B를 TP2로 실행했다.
같은 두 GPU에 Generator와 Verifier를 상주시킨 Worker 조합을 두 개 만들었다.
Rank당 명시적 KV는 Generator 6 GiB, Verifier 2 GiB다.
Native 34B Score Probe와 세 Online Arm이 모두 실행됐다.
세 Arm은 배치의 같은 서버 시작을 공유한다.

| Offered QPS | 요청 | 실제 도착률 (req/s) | Final p95 (s) | 검증 완료 | 60초 검증 완료 | 60초 완료 GP (답/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | 96 | 2.220 | 65.757 | 96/96 | 87/96 | 0.8703 |
| 4.00 | 96 | 3.552 | 92.835 | 96/96 | 30/96 | 0.2558 |
| 4.00 | 512 | 4.085 | 298.211 | 119/512 | 28/512 | 0.0661 |

N512에서 393개 요청이 Timeout으로 실패했다.
내부 창에는 379개 요청이 도착했고, 유효 답변 22개가 완료됐다.
이 Arm은 `UNSTABLE_OBSERVED`다.
N512의 평균 Native Queue는 Generator 14,559.13 ms 및 V 12,258.15 ms였다.
세 Arm 모두 Native Preemption은 0건이었다.
표의 Final p95는 완료한 요청에 한정한다.
Timeout은 완료 수와 Goodput에 남긴다.

N96과 N512의 도착 Prefix Hash는 일치하지 않았다.
두 Arm의 차이를 같은 시작 요청을 연장한 인과 대조로 해석하지 않는다.
QPS 2.50의 N96은 60초 완료 비율 90%를 넘었다.
이 짧은 Arm은 지속 가능 용량의 증거가 아니다.
동일 GPU 및 Trace의 TP 분리 대조를 별도로 비교한다.

원본: `m5_cal_tp_agg_4g`.
집계: `review/m5_cal_tp_agg_2310/runs.json`.

## M5 TP2의 Wave와 2개 TP1 Replica의 부하 비교

GPU 6–7에서 V Worker의 TP 및 Replica 구성을 비교했다.
각 비교 쌍에서 Generator 배치와 총 명시적 KV는 같다.
V Sequence 제한은 Worker당 24다.
따라서 V 전체 Sequence 제한은 TP1 두 Replica에서 48, TP2 한 Worker에서 24다.
이 대조는 동일 GPU 예산의 배치 비교다.
Replica를 제외한 TP Kernel 효과만 분리하지 않는다.

단독 Score Probe는 각 크기의 동일한 후보를 같은 순서로 사용했다.
Batch 8의 평균 입력은 1,132.250 Tokens였다.
Batch 32는 1,177.938 Tokens였다.
배치마다 Wave를 네 번 실행했다.
아래 값은 한 V Worker의 Client RPC 중앙값이다.

| Generator 배치 | V 구성 | Batch 8 중앙값 (ms) | Batch 32 중앙값 (ms) | QPS 4.00·N512의 60초 검증 완료 | 60초 GP (답/s) |
|---|---|---:|---:|---:|---:|
| 2PD | TP2 ×1 | 587.809 | 2,469.905 | 100/512 | 0.3666 |
| 2PD | TP1 ×2 | 958.250 | 3,959.205 | 185/512 | 0.8187 |
| 1P/1D | TP2 ×1 | 587.130 | 2,471.644 | 99/512 | 0.3597 |
| 1P/1D | TP1 ×2 | 963.392 | 3,979.372 | 190/512 | 0.8346 |

한 Worker의 Score Wave는 두 대조에서 모두 TP2가 빨랐다.
같은 GPU 예산의 온라인 부하에서는 TP1 Replica 두 개가 60초 Goodput에서 앞섰다.
2PD 쌍의 Native V Queue 평균은 TP2 10,919.23 ms와 TP1 6,178.26 ms였다.
1P/1D 쌍은 각각 10,809.25 ms와 3,476.76 ms였다.
N512의 네 Arm은 같은 도착 및 Search Trace를 사용했다.
네 Arm 모두 `UNSTABLE_OBSERVED`였다.
같은 QPS의 N96에서는 네 Arm 모두 96/96건을 60초 안에 검증했다.
따라서 단일 Wave 지연이나 짧은 완료율로 장시간 적격을 판단하지 않는다.
Wave 지연 합으로 온라인 GPU 시간을 계산하지 않는다.

원본: `m5_cal_tp_4g`의 `score_probe.json`과 Native Trace.
집계: `review/m5_tp_complete_0016/runs.json`.

## 용량 모델에 사용하는 값

P 및 D는 Token 처리율을 별도로 유지한다.
Scoring V는 Candidate 처리율을 유지한다.
Generative V는 Critique 입력, Critique 생성, Verdict를 구분한다.
다른 모델의 역할을 같은 단위로 바꾸지 않는다.
Observer Gate를 못 넘은 GPU 시간은 용량 모델의 물리 계측으로 넣지 않는다.
장시간 Native Window에서 달성한 완료율은 해당 배치의 관측 하한으로만 사용할 수 있다.

## 통합 Native의 저비용 Host Observer

M1 Full PDV, GPU 0–2, Beam4 및 QPS 2.50을 사용했다.
같은 Arrival Trace의 96건을 Clean, 6초 Counter Polling, Clean 순서로 실행했다.
세 실행은 같은 Native 시작을 공유했다.
가운데 실행에서 Native Worker별 Counter 표본 30개를 얻었다.

| 지표 | 첫 Clean | Polling | 둘째 Clean | Clean 평균 대비 | Clean 간 Drift |
|---|---:|---:|---:|---:|---:|
| Final p95 | 20.729 s | 19.705 s | 19.910 s | −3.02% | −3.95% |
| TPOT p95 | 10.649 ms | 10.282 ms | 10.301 ms | −1.84% | −3.27% |
| TBT p99 | 21.232 ms | 20.920 ms | 20.787 ms | −0.42% | −2.09% |
| 완료율 | 1.5955답/s | 1.6110답/s | 1.6140답/s | +0.39% | +1.16% |

모든 지정 지표의 절대 변화 및 Drift가 5% 이하였다.
이 조건의 Polling은 `QUALIFIED_HOST_OBSERVER`다.
가운데 실행이 빨라진 수치를 Polling의 성능 이득으로 해석하지 않는다.
이 실험은 GPU Kernel Active Time 또는 P/D/V의 물리 GPU 비중을 측정하지 않는다.
원본은 `m1_dev_observer_3g/full_1p1d1v`다.
집계는 `review/observer3_2017.json`이다.

## 통합 Full PDV의 적격 Device Counter

M1 Full PDV에서 P는 GPU 4, D는 GPU 5, V는 GPU 3을 사용했다.
Beam4 검증 간격은 4, Offered QPS는 2.25다.
Clean, GPM 계측, Clean의 각 Arm은 같은 Native 시작과 N512 Trace를 사용했다.
Preflight에서 세 역할 모두 실제로 실행됐다.
계측 Arm의 도착 창은 228.885초였다.
NVML GPM 표본 간격은 0.5초였다.
각 GPU의 유효 창은 447개였다.
세 역할의 창 Coverage는 모두 99.81% 이상이었다.

계측 Arm의 Final p95는 16.960 s였다.
Clean의 Final p95는 17.090 s 및 17.036 s였다.
모든 지정 Observer 지표의 절대 변화와 Clean Drift는 5% 이하였다.
이 조건에서 최대 절대 변화는 1.62%였다.
최대 절대 Drift는 2.81%였다.

| 역할 | Graphics Active | SM Busy | Tensor Active | DRAM BW | 누적 Graphics-active GPU-s/요청 |
|---|---:|---:|---:|---:|---:|
| P | 23.20% | 16.75% | 7.05% | 13.04% | 0.1035 |
| D | 97.36% | 73.75% | 6.76% | 64.38% | 0.4344 |
| V | 13.67% | 10.50% | 7.71% | 5.68% | 0.0610 |

분모는 Offered 512건이다.
이 표는 역할 전용 GPU 전체의 시간 가중 Device Counter다.
요청별 Kernel Active Time, Queue, Quiet Window 또는 단계 간 Overlap이 아니다.
이 Search 및 부하에서는 D의 Graphics Active와 DRAM BW가 가장 높았다.
다른 검증 간격이나 검증기의 물리 비중으로 일반화하지 않는다.
원본은 `m1_dev_long_gpm_3g_early/gpm_summary.json`이다.
이미 확보한 대조를 반복할 필요가 없어 기존 대기 Probe는 GPU 예약 전에 종료했다.

## Live Search의 Native Iteration 분포

M1 Beam4의 QPS 5.85·N512를 GPU 4–7에서 비교했다.
Warm-up 다음과 측정 종료의 Native Histogram 차이를 사용했다.
설치된 Runtime은 계산한 Prompt Token과 생성 Token의 합을 이 Histogram에 기록한다.
따라서 순수 Decode Batch의 Sequence 수로 해석하지 않는다.
여러 Worker의 Histogram은 동일 Bucket에서 합쳤다.

| 배치 | Generator Iteration 수 | 16 Token 이하 | 32 Token 이하 |
|---|---:|---:|---:|
| Agg DP4 | 27,811 | 7,698/27,811 (27.68%) | 12,019/27,811 (43.22%) |
| 2PD/2V | 20,644 | 3,159/20,644 (15.30%) | 4,874/20,644 (23.61%) |
| 3PD/1V | 60,084 | 33,459/60,084 (55.69%) | 52,189/60,084 (86.86%) |

같은 도착 Trace라도 Native Generator의 작은 Iteration 비중이 달랐다.
큰 고정 제출 Wave가 모든 배치의 실행 모양을 대표하지 못한다.
3PD/1V는 가장 긴 Native Queue가 V에 있었다.
3PD/1V의 V Iteration은 1,765회였다.
이 중 1,677회(95.01%)가 2,048 Tokens를 넘었다.
2PD/2V의 같은 범위는 1,500/3,297회(45.50%)였다.
작은 Generator Iteration과 큰 V Iteration이 같은 실행에서 나타났다.
동시에 Generator Replica 수와 실제 완료 시간도 달랐다.
이 결과만으로 V 대기가 작은 Iteration을 만든 독립 원인이라고 단정하지 않는다.
활성 V 수만 바꾸는 고정 상주 대조에서 같은 계측을 다시 사용한다.

원본은 `m1_cal_pressure_4g`다.
초기 집계는 `review/scheduled_iterations_2138/runs.json`이다.

## M4 시작 설정 복구

14B Generator와 ThinkPRM-14B의 공동 배치 처음 두 조건은 Native 시작 Gate에서 실패했다.
Generator 상주 뒤 남은 메모리는 40.73 GiB였다.
V의 예약 비율 0.52는 41.18 GiB를 요구했다.
이 오류를 14B 두 모델의 구조적 상주 불가로 해석하지 않는다.
Native TP1 Launcher에서 예약 비율을 0.47로 변경했다.
Weight와 두 명시적 KV 용량 8 GiB는 유지했다.

Agg DP2와 PV/D의 새 네 Arm은 실제로 실행됐다.
각 Arm의 유효 검증은 16/16건이다.
같은 낮은 QPS의 Beam2·검증 간격 4에서 180초 내 유효 완료는 Agg 10/16과 PV/D 16/16이었다.
원시 정답은 Agg 12/16과 PV/D 11/16이었다.
각각 독립 Native 시작 한 번의 소규모 보정이다.
해당 Arm을 품질 보존이나 일반화의 근거로 쓰지 않는다.
M4의 전용 V와 새 공동 배치의 결과는 예약 비율 변경 전후를 구별한다.

## 8GPU 측정 중 JIT의 Native Sampler 대조

원래 8GPU Held-out의 모든 Worker가 실제 Warm 요청을 처리했다.
다섯 배치에서 측정 중 다른 Triton 구성이 JIT됐다.
Agg 로그에는 Split 2의 Top-p Stats, Step 및 Mask가 있었다.
해당 로그만으로 Compile이 일으킨 Online 지연의 크기는 알 수 없다.

GPU 3의 H100에서 설치된 Native Top-p Sampler를 직접 호출했다.
입력은 합성 FP32 Logit이다.
모델 Forward나 HTTP 호출은 없다.
H100의 실제 SM 수는 132였다.
Batch 16, 24, 48은 각각 Split Bucket 8, 4, 2였다.
매 프로세스에 별도의 새 Triton Cache를 사용했다.
두 대조 쌍의 실행 순서는 서로 반대였다.

| 측정 Batch | Bucket | Batch 16만 미리 호출: 첫 Wall (ms) | 세 Bucket을 미리 호출: 첫 Wall (ms) |
|---|---:|---:|---:|
| 16 | 8 | 0.646–0.756 | 0.598–0.715 |
| 24 | 4 | 1,784.908–1,800.860 | 0.521–0.526 |
| 48 | 2 | 1,716.971–1,756.038 | 0.831–0.832 |

호출 전후의 GPU 동기화 경계에서 Wall Time을 쟀다.
첫 비용에는 Host Compile 및 Kernel 실행이 함께 들어간다.
두 Bucket을 미리 준비하는 추가 Wall 비용은 3.478–3.649초였다.
같은 Batch에서 두 준비 방식의 최종 Logit Mask Hash는 일치했다.
따라서 일부 모양만 준비하면 새 Bucket의 첫 호출이 느려질 수 있음을 확인했다.
이 계측은 `DIAGNOSTIC_NATIVE_SAMPLER_MICROBENCHMARK_NOT_ONLINE`이다.
원래 8GPU Arm의 적격성이나 Online Tail 감소를 입증하지 않는다.
원본: `m1_native_sampler_bucket_g3_wait_retry/physical_control.json`.
