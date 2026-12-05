# H100 Native PDV: 검증 비용, 피드백, 배치

## 핵심 결론

7B 이상의 생성기에서도 검증이 최종 답변 경로를 지배했다. Qwen3-8B와 ThinkPRM-14B의 MATH-500 Best-of-2에서 V가 평균 노출 경로의 약 78.5%를 차지했다. 이것은 Client Critical Path의 비중이다. GPU-seconds의 비중은 아니다.

같은 4GPU 배치에서 ThinkPRM의 KV 예산만 8→16 GiB로 올리자 최종 p95가 17.48% 낮아졌다. 두 GPU 집합에서 Native 선점도 322회 및 254회에서 각각 0회로 줄었다. 전체 V KV 용량을 동일하게 맞춘 비교에서는 V 한 대와 두 대의 최종 p95가 비슷했다. 검증기 대수가 아니라 KV 용량이 큰 차이를 설명할 수 있는 조건을 발견했다. 이 결과는 품질과 절대 Decode Gate를 통과한 배치 개선이 아니다.

Scoring PRM을 분리하면 같은 GPU 예산에서 긴 Decode 간격을 줄일 수 있었다. 3GPU Held-out에서 `(PD)(PD)(V)`의 최종 답변 p95는 완전 집계 대비 25.86% 짧았다. Verified Goodput은 2.833배였다. 그러나 세 시작 모두 Offered Decode 통과율 95%를 충족하지 못했다. 품질 비열등성도 입증하지 못했다. 두 수치는 적격 Method의 성능 개선이 아니다.

Llemma-7B와 34B Scoring V에서는 4GPU의 총 V KV를 동일하게 유지해도, 고부하에서 V 두 대의 최종 p95가 21.09% 낮았다. V의 평균 대기도 줄었다. 그러나 Verified Goodput은 0.979배였고 TBT p99는 11.54% 늘었다. 적격 배치의 승리로 보지 않는다.

제출 작업량을 고정한 Replay에서 피드백 간선은 최종 지연과 Decode 적격 여부에 영향을 주었다. 이 효과만으로 실제 검색의 최적 배치가 달라진다는 근거는 얻지 못했다. 별도의 Feedback-aware Optimizer에 대한 연구 주장은 이 두 질문을 분리해야 한다.

## 실행 범위와 측정 정의

H100 SXM 80GB 8대를 사용했다. GPU별 보고 용량은 81,559 MiB였다. NVLink/NVSwitch 연결은 `NV18`이었다. GPU 0–3과 GPU 4–7은 서로 다른 CPU NUMA 노드에 연결됐다. Driver는 570.211.01이었다. Native vLLM Wheel은 0.32.0+cu129였다. Wheel이 보고한 `g5df63a720`을 [정확한 Upstream Commit](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be)으로 확인했다. NIXL은 1.4.1이었다.

2026-12-05 00:34:13–11:11:12 KST의 Native 예약 188개를 기록했다. 첫 시작부터 마지막 종료까지 약 10시간 37분이었다. GPU별 예약 시간을 합하면 75.597 GPU-hours였다. 시작, 준비, 종료를 포함한다. GPU Kernel 활성 시간과 Burner 시간은 포함하지 않는다. 공개 SPEX SGLang 대조의 기동부터 마지막 Client 영수증까지는 별도 0.182 GPU-hours였다. [예약 영수증](../pdv_feedback_aware_placement/evidence/tables/reservations.json), [GPU·CPU 환경](../pdv_feedback_aware_placement/evidence/raw/environment.json).

실험 종료 후 GPU 0–7에 승인 Burner를 복구했다. 11:12:14 KST에 각 GPU의 승인된 Session 소유와 새 Token 생성을 확인했다. 원본 Checkout의 HEAD와 Git Index 해시가 시작 시점과 일치했다. [전체 GPU 복구 영수증](../pdv_feedback_aware_placement/evidence/raw/restore_ready.json).

[이전 3GPU PDV 실험](https://github.com/jyssys/MLLM-EP/blob/a0d35e4a3978d5f627b73f4e915426b2c9aefd5e/poc_flashvep/reports/pdv_disaggregation_final_summary.md)의 중심 Workload는 Best-of-4였다. Hybrid의 TBT p99는 완전 집계보다 45.9% 낮았다. 당시 최종 p95 비율은 0.908 [95% CI 0.651, 1.266]이었다. 이번에는 반복 검증이 있는 Semantic Beam을 주요 Workload로 삼았다. 이 두 실험을 같은 검색과 도착 Trace의 성능 개선으로 비교하지 않는다.

P/D의 모델 실행, KV 관리, Chunked Prefill, CUDA Graph, HTTP API에는 Native vLLM을 사용했다. V에는 Native Pooling 또는 Native Generation을 사용했다. Coordinator에서 도착, Rounds, 검증 RPC, 최종 점수 선택을 실행했다. 비용은 Client의 최종 답변 시간에 포함했다. Llemma의 공개 Reward 식은 Native Model Plugin으로 추가했다. 별도의 PyTorch Serving Engine은 만들지 않았다.

대화형 기준은 TTFT ≤5초, 요청별 TPOT ≤33ms, 모든 관측된 양의 Token Gap ≤34ms, 최종 답변 ≤60초다. Decode 통과율의 분모는 실패를 포함한 모든 Offered 요청이다. Verified Goodput은 검증을 완료한 정답 중 모든 대화형 기한을 만족한 답변 수를 관측 초로 나눈 값이다. 배치 적격 판정은 Decode 통과율 ≥95%와 품질 비열등성을 별도로 요구한다. 품질 비열등성의 95% CI 하한은 −1.0%p다.

TTFT는 Coordinator가 받은 첫 생성 후보 토큰까지다. TPOT와 양의 Gap은 생성기 HTTP Stream에서 측정했다. Reasoning 단계 사이에 검증을 기다린 시간은 별도의 Feedback Stall이다. 한 후보만 최종 사용자에게 Stream한 결과로 해석하지 않는다. 생성형 V의 Critique는 최종 답변 시간에 포함되며 생성기 Decode SLO에는 포함되지 않는다.

비대화형 Profile은 검증을 완료한 정답과 최종 답변 ≤120초를 요구한다. Decode 기준의 대체가 아니다. 모든 온라인 결과의 Throughput은 유한 Cohort에 관한 값이다.

## 1. 실제 Workload와 검증 비용

아래 수요 칸은 동일한 GPU 조건에서의 물리적 Kernel 수요를 뜻한다. 적격 계측값이 없는 조합은 `NOT_MEASURED`로 표시한다. 괄호의 수치는 노출된 Client 경로의 평균이다. 집계 생성기의 P와 D는 그 경로 안에서 분리하지 않는다.

| Dataset | Generator | Verifier | Search | Offered QPS | P Demand | D Demand | V Demand | Verification Intensity | Feedback Stall |
|---|---|---|---|---:|---|---|---|---:|---|
| MATH-500 | Qwen3-8B | Qwen2.5-Math-PRM-7B | Beam | 0.65 | NOT_MEASURED (0.411초) | NOT_MEASURED (4.828초) | NOT_MEASURED (0.432초) | 0.025323 | p95 459.59 ms. 다음 생성을 막은 간선 192/32건 |
| MATH-500 | Qwen3-8B | Skywork Reward V2 8B | Best-of-4 | 1.5 | NOT_MEASURED | NOT_MEASURED (PD: 4.603초) | NOT_MEASURED (0.124초) | 0.001724 | 최종 순위만 의존 |
| MATH-500 | Llemma-7B | Llemma Reward 34B | Beam | 0.65 | NOT_MEASURED | NOT_MEASURED (PD: 2.978초) | NOT_MEASURED (0.478초) | 0.011370 | p95 1,058.64 ms. 3.781 V 호출/요청 |
| MATH-500 | Qwen3-8B | ThinkPRM-14B | Best-of-2 | 0.5 | NOT_MEASURED | NOT_MEASURED (PD: 5.790초) | NOT_MEASURED (21.172초) | 0.001656 | 최종 순위만 의존 |

Verification Intensity의 단위는 전체 생성 토큰당 Candidate Scoring 수다. 호출 수는 실제 처리량을 대신할 수 없다. ThinkPRM은 Score 앞에 AR Decode를 수행했다. 16건에서 생성기의 19,326 tokens보다 V의 45,265 tokens가 많았다. 판정은 15/16건에서 모든 후보에 대해 유효했다. 절대 Decode 통과는 11/16이었다.

수학용 Scoring PRM의 GPQA Beam은 4/32건을 맞혔다. ThinkPRM GPQA Held-out은 24건 중 19건에서 모든 판정을 반환했다. 정답은 4건이었다. LiveCodeBench 공개 테스트에서 Best-of-2가 선택한 답은 8/24건을 통과했다. 첫 후보도 8/24건이었다. 후보 중 맞는 답이 있었던 상한은 10/24건이었다. 숨겨진 LiveCodeBench 테스트는 평가하지 않았다. 따라서 수학의 결과를 과학과 코딩의 검증 품질로 일반화하지 않는다.

4GPU GPQA Thinking에서 V를 1개에서 2개로 늘리면 최종 p95는 123.795초에서 89.189초로 줄었다. Offered는 각각 16건이었다. 유효한 전체 판정은 12/16건에서 8/16건으로 줄었다. Decode 통과는 9/16건에서 2/16건으로 줄었다. 낮은 지연을 도메인 일반화의 증거로 보지 않는다.

별도 2GPU의 Skywork ORM Best-of-2에서 과학 정답은 22/48건이었다. 같은 후보의 첫 답은 21/48건이었다. Paired 차이는 +2.08%p [95% CI −4.17, +8.33]%p였다. Decode는 0/48건을 통과했다. 공개 코딩 테스트에서는 선택이 10/24건, 첫 답이 9/24건을 통과했다. Decode는 24/24건이었다. 서로 다른 Workload에서 별도 V를 실행할 수 있었다. 이 표본으로 도메인 간 배치 일반화나 검증 정확도 향상을 입증하지 않았다.

새로운 2GPU 대조에서는 같은 과학 48문제와 공개 코딩 24문제에서 전용 V, D와 공유한 V, P와 공유한 V를 각각 실행했다. V HTTP p95는 과학에서 578.54, 1,078.32, 909.99 ms였다. 코딩에서는 125.60, 279.31, 223.92 ms였다. D 공유의 V 응답이 두 도메인에서 가장 느렸다. 과학 Decode는 세 배치 모두 0/48이었다. 코딩 Decode는 19/24, 21/24, 24/24였다. 각 배치의 서버 시작은 한 번이다. 같은 초기 문제와 Seed는 실제 검색의 동일 출력을 보장하지 않았다. 이 비교로 GPU 자원 간섭의 독립 효과를 확정할 수 없다.

다른 MATH-500 32문제의 Best-of-2에서는 V가 평균 노출 경로의 약 81.8%였다. Qwen3-8B와 ThinkPRM-14B를 사용했다. V의 출력은 102,897 tokens였고 생성기의 출력은 45,618 tokens였다. V HTTP p95는 59.075초였다. 최종 p95는 71.558초였다. 29/32건에서 모든 판정이 유효했다. Decode는 16/32건을 통과했다. 큰 Scoring PRM이 아니라 더 작은 Generative Verifier가 이 경로의 병목이었다.

4GPU의 2라운드 Beam에서는 복제 예산을 생성기 3대와 V 1대에서 생성기 2대와 V 2대로 바꿨다. 완료 건수는 16/20에서 20/20으로 늘었다. 완료 요청의 최종 p95는 177.984초에서 144.447초로 줄었다. Feedback 대기 p95는 150.277초에서 109.890초로 줄었다. 두 배치 모두 정답은 12/20건이었다. 이 선별은 배치별 서버 시작 1회다. 완전한 판정을 반환하더라도 Critique가 출력 한도에 도달한 후보가 있었다. 최종 품질에 대한 비열등성 입증은 아니다.

후속 4GPU 혼합 Beam·Best-of-2에서는 같은 G3/V1에 8 GiB와 16 GiB를 사용했다. 최종 p95 비율은 0.825 [95% CI 0.798, 0.854]였다. Verified Goodput은 2.753배 [2.667, 2.831]였다. V 평균 Queue는 두 짝에서 각각 7,615.340→0.374 ms와 6,910.187→0.210 ms였다. 품질 차이는 −3.13%p [−7.81, 0.00]%p였다. 두 구성 모두 한 짝에서 Decode 30/32로 95%를 놓쳤다. 두 시작의 이득을 Method GO로 보지 않는다.

같은 문제와 도착 Trace를 사용한 G2/V2의 기본 시작을 추가 비교했다. V 한 대에 16 GiB를 둔 배치 대 V 두 대에 8 GiB씩 둔 배치의 최종 p95 비율은 0.996 [95% CI 0.982, 1.011]이었다. Verified Goodput 비율은 0.946 [0.764, 1.186]이었다. 총 V KV 예산과 GPU 예산을 맞췄다. 배치 간 측정 시각과 생성기 복제 수는 달랐다. 이 비교로 복제의 효과가 항상 없다고 결론 내리지 않는다.

두 H100의 APC OFF 단독 계측에서 Critique의 1,024-token 후속 생성 중앙값은 12.000–12.306초였다. 한 토큰 Verdict의 긴 입력은 Native Prefill 평균 162.824–368.918 ms를 사용했다. Critique는 Decode가 길었고 Verdict에는 후속 Decode가 없었다. 둘을 같은 V 호출 하나로 계상하면 이 차이가 사라진다. 단독 Sequence 시간이며 Live GPU 활성 시간은 아니다.

## 2. 동일 GPU 예산의 실제 배치

MATH-500 Held128, Semantic Beam, 2.5 req/s에서 배치마다 독립 서버 시작 3회를 수행했다. 세 시작은 각각 같은 문제 128개와 동일한 도착 Seed를 공유한다.

| 배치 | 최종 p95 (초) | TTFT p95 (초) | TPOT p95 (ms) | TBT p99 (ms) | Verified Goodput (답변/s) | Decode 통과 | 정확도 |
|---|---:|---:|---:|---:|---:|---|---:|
| (PDV)×3 | 17.253 | 5.295 | 14.019 | 31.401 | 0.450 | 34/128, 25/128, 31/128 | 72.66% |
| (PD)(PD)(V) | 12.792 | 1.597 | 9.326 | 23.530 | 1.274 | 100/128, 91/128, 106/128 | 71.61% |
| (P)(D)(V) | 13.111 | 1.469 | 10.204 | 21.690 | 1.024 | 90/128, 87/128, 70/128 | 71.61% |

표의 분위수는 서버 시작별 분위수의 평균이다. `(PD)(PD)(V)` 대 완전 집계의 최종 p95 비율은 0.741 [95% CI 0.685, 0.843]이었다. Verified Goodput 비율은 2.833 [2.659, 2.951]이었다. TBT p99 비율은 0.749 [0.732, 0.772]였다. Paired 정확도 차이는 −1.04%p [−3.91, +1.82]%p였다.

세 배치의 완료 처리율 평균은 각각 2.169, 2.177, 2.163 답변/s였다. 관측 시간에 GPU 예산을 곱하고 정답 수로 나눈 비용은 각각 1.913, 1.931, 1.942 GPU-seconds였다. SLO 및 검증을 통과한 정답당 비용은 6.698, 2.371, 2.937 GPU-seconds였다. 시작마다 산출한 비용의 평균이다. 실제 Kernel 활성 시간은 아니다. 관측한 Goodput 차이는 완료 처리율의 증가보다 SLO 통과율의 차이와 관련됐다.

완전 분리 대 `(PD)(PD)(V)`의 최종 p95 비율은 1.025 [0.992, 1.086]였다. Verified Goodput은 0.804배 [0.688, 0.919]였다. TPOT p95는 1.094배 [1.074, 1.127]였다. TBT p99는 0.922배 [0.903, 0.941]였다. 정확도 차이는 0.00%p [−2.86, +2.86]%p였다. 전용 V 자체와 생성기 복제 수의 영향을 이 비교에서 분리할 수 없다.

모든 요청에서 양의 Gap 34ms 기준을 적용했다. 가장 낮은 TBT p99가 가장 높은 Decode 통과율을 뜻하지 않았다. 첫 Held128 Hybrid에서 127,537개 양의 Gap 중 82개가 34ms를 넘었다. 이 82개가 28/128건의 TBT 실패에 걸쳐 있었다. 이를 독립 Gap으로 계산하면 45.33% 실패를 예측한다. 관측 TBT 실패 비율은 21.875%였다.

### 배치 Crossover

초기 선별의 `Best Eligible Placement`는 Decode 통과율 및 양의 Verified Goodput으로 제한한다. 품질 비열등성과 독립 실행을 통과한 최종 배치가 아니다.

| Workload | GPU Budget | Offered QPS | Best Eligible Placement | Final p95 | Verified Goodput | Decode SLO | Accuracy |
|---|---:|---:|---|---:|---:|---|---:|
| MATH-500 초기 Beam, 32건 | 3 | 0.25 | (PD)(PD)(V) | 9.444초 | 0.159 답변/s | 32/32 | 75.00% |
| MATH-500 초기 Beam, 32건 | 3 | 0.65 | (P)(D)(V) | 10.213초 | 0.363 답변/s | 31/32 | 71.88% |
| MATH-500 초기 Beam, 32건 | 3 | 2.5 | (P)(D)(V) | 11.067초 | 1.025 답변/s | 32/32 | 65.63% |
| MATH-500 초기 Dynamic, 32건 | 2 | 1.5 | (PD)(V) | 10.648초 | 0.810 답변/s | 32/32 | 71.88% |
| MATH-500 초기 Dynamic, 32건 | 3 | 1.5 | (PD)(V)(V) | 10.759초 | 0.812 답변/s | 31/32 | 75.00% |
| MATH-500 초기 Dynamic, 32건 | 4 | 1.5 | (PD)(PD)(V)(V) | 9.912초 | 0.784 답변/s | 32/32 | 71.88% |
| MATH-500 128문제, Semantic Beam, 시작 3회 | 3 | 0.35 | NO_FEASIBLE_PLACEMENT | — | — | 최고 125/128, Hybrid 2회만 ≥95% | — |
| MATH-500 새 128문제, Semantic Beam, 시작 3회 | 3 | 2.5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 106/128 | — |
| MATH-500 새 256문제, Semantic Beam, 시작 3회 | 3 | 0.65 | NO_FEASIBLE_PLACEMENT | — | — | 최고 248/256, 1회만 ≥95% | — |
| MATH-500 128문제, Semantic Beam, GPU 집합 교차 2회 | 4 | 0.65 | (PD)×3 + V, Decode 선별 | 9.871초 | 0.412 답변/s | 122/128, 122/128 | 69.92% |
| MATH-500 128문제, Semantic Beam, GPU 집합 교차 2회 | 4 | 2.5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 126/128, 모든 시작 통과 없음 | — |
| 같은 128문제, 새 도착 Seed, 준비 16건, 집합 교차 2회 | 4 | 0.65 | (PD)×2 + V×2, Decode 선별 | 10.241초 | 0.428 답변/s | 124/128, 126/128 | 70.31% |
| 같은 128문제, 새 도착 Seed, 준비 16건, 집합 교차 2회 | 4 | 2.5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 120/128 | — |
| MATH-500 128문제, 34B V, 폭 2, 총 V KV 일치, 네 짝 | 4 | 1 | NO_FEASIBLE_PLACEMENT | — | — | 최고 128/128, 모든 시작 통과 없음 | — |
| 같은 128문제, 34B V, 폭 2, 총 V KV 일치, 네 짝 | 4 | 2.5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 125/128, 모든 시작 통과 없음 | — |
| 같은 128문제, 34B V, 폭 4, 총 V KV 일치, 네 짝 | 4 | 1 | NO_FEASIBLE_PLACEMENT | — | — | 최고 125/128, 모든 시작 통과 없음 | — |
| MATH-500 새 256문제, Semantic Beam, 시작 3회 | 8 | 2.5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 206/256 | — |
| MATH-500 새 256문제, Semantic Beam, 시작 3회 | 8 | 5 | NO_FEASIBLE_PLACEMENT | — | — | 최고 214/256 | — |

초기 3GPU에서 부하에 따라 적격 선두가 바뀌었다. 독립 시작을 반복한 128문제에서는 이 조건의 적격 배치가 없었다. 측정하지 않은 배치까지 불가능하다는 뜻은 아니다.

같은 Prompt와 Seed를 가진 첫 Branch 256개 중 237–244개에서만 Token 출력이 일치했다. 독립 시작은 3회다. 이 차이는 첫 V 호출 전에 발생했다. 배치에 따른 정확도 차이와 Seed 설정의 동일성은 별도로 확인했다.

64문제의 Native 정합성 대조에서 Batch Invariance를 적용하면 두 배치의 첫 Branch 토큰은 128/128개가 일치했다. 최종 텍스트도 64/64건이 일치했다. 같은 입력에서 비교한 V 점수 1,076개도 모두 같았다. 기본 모드의 첫 Branch 일치는 122/128개, 최종 텍스트 일치는 5/64건이었다. 이 64문제의 결과는 정합성 대조다. 기본 실행과 Batch Invariance의 성능 차이를 입증하지 않는다.

별도의 단독 생성 대조에서 같은 Prompt와 고정 64-token 출력의 Batch Invariance를 ON/OFF했다. GPU 두 대에서 실행 순서를 바꿨다. 제출 폭 1, 4, 16의 TPOT p50은 기본 6.913–7.321 ms에서 Invariance 20.300–21.408 ms로 늘었다. 같은 GPU에서 2.80–3.09배다. NIXL과 V가 없는 조건에서 재현했다. 이 비용은 Native 실행 모드의 영향이다. Live Search의 34 ms 초과 Gap을 모두 설명하지는 않는다.

정합성을 높인 같은 모드에서 Hybrid와 Full을 각각 세 번 시작했다. 0.65 및 2.5 req/s의 여섯 짝 모두에서, 짝마다 첫 Branch 토큰 256/256개와 최종 텍스트 128/128건이 같았다. 같은 V 입력의 점수 2,242개도 각 짝에서 모두 같았다. 두 배치 모두 모든 시작에서 정답은 89/128건이었다.

이 모드에서 Full 대 Hybrid 최종 p95 비율은 0.65 req/s의 1.028 [95% CI 1.018, 1.044]과 2.5 req/s의 1.011 [0.997, 1.023]이었다. 저부하 Decode는 Full 0/128 세 번, Hybrid 0/128·2/128·2/128이었다. 고부하는 둘 다 0/128 세 번이었다. 결과가 정확히 같아도 적격 Serving 성능은 보장되지 않았다. 기본 Native 모드와 Invariance 모드의 배치 비율을 직접 한 효과로 합치지 않는다.

완전 집계까지 포함한 같은 모드의 아홉 시작에서는, 두 부하에 걸쳐 세 배치를 18쌍으로 비교했다. 각 쌍의 전체 생성 Branch 3,525개, V 입력과 점수 2,242개, 최종 텍스트 128건이 모두 일치했다. V 입력은 비교 대상의 교집합에만 한정하지 않았다. 18개의 독립 시작이 아니라, 같은 시작들을 여러 쌍으로 비교한 수다. Hybrid 대 완전 집계 최종 p95 비율은 0.65 req/s에서 0.938 [95% CI 0.933, 0.945]였고, 2.5 req/s에서 0.790 [0.788, 0.791]이었다. 높은 부하에서 상대 차이는 20.97%였다. 높은 부하에서 세 배치의 아홉 시작은 모두 Decode 0/128이었다. 절대 SLO를 충족한 결과는 아니다.

4GPU에서 두 Hybrid 배치를 각각 네 번 시작했다. 두 부하에서 G2/V2 대 G3/V1의 최종 p95 비율은 0.983 [95% CI 0.978, 0.989]와 0.982 [0.974, 0.987]였다. 낮은 부하의 최고 Decode는 7/128건이었다. 높은 부하의 최고는 1/128건이었다. 네 짝 모두에서 출력이 일치하지는 않았다. GPU 4–7에서는 두 시작과 두 부하 모두 전체 검색 경로가 같았다. GPU 0–3에서는 같은 배치를 재시작해도 일부 첫 Branch와 최종 출력이 달랐다. 두 배치 모두 생성 단계를 GPU 내에 집계했다. 차이는 첫 V 호출 전에도 나타났다. V 또는 NIXL이 그 차이의 필수 원인은 아니다. [4GPU 정합성 모드의 실측](../pdv_feedback_aware_placement/evidence/figures/31_4gpu_batch_invariant_placement.png).

GPU 1과 5의 단일 Native 생성기에서 실제 첫 단계의 n=2 입력을 다시 실행했다. 3GPU 및 4GPU 원본마다 32문제를 사용했다. V와 NIXL은 사용하지 않았다. 두 실행 모드와 두 GPU의 모든 조건에서 제출 폭 1과 8의 Branch는 각각 64/64개 일치했다. 같은 실행 모드는 GPU를 바꿔도 원본별 32/32건 일치했다. 같은 GPU에서 기본 실행과 Eager를 비교하면 원본별로 27/32건과 29/32건이 일치했다. Eager가 같은 샘플을 유지하는 대체 경로라고 가정할 수 없다. 이 진단은 원래 4GPU의 기본 실행 모드 내부 불일치를 재현하지 못했다. [정합성 진단 표](../pdv_feedback_aware_placement/evidence/tables/search_equivalence.json).

새 256문제의 0.65 req/s에서 완전 분리 대 Hybrid의 최종 p95 비율은 1.101 [95% CI 1.089, 1.116]였다. Verified Goodput 비율은 0.971 [0.919, 1.004]였다. Paired 정확도 차이는 −0.13%p [−2.21, +1.95]%p였다. Hybrid의 Decode 통과는 235/256, 243/256, 248/256이었다. 완전 분리는 240/256, 237/256, 234/256이었다. 저부하에서도 세 독립 시작을 통과한 적격 배치는 없었다.

0.35 req/s의 128문제에서는 Hybrid가 125, 123, 117건을 통과했다. 완전 분리는 117, 114, 101건을 통과했다. 완전 분리 대 Hybrid의 최종 p95 비율은 1.058 [95% CI 1.033, 1.072]였다. Verified Goodput 비율은 0.913 [0.901, 0.927]였다. 이 비교에서도 어느 배치도 절대 Decode 기준을 세 번 통과하지 못했다.

4GPU 확인에서는 준비와 도착 Seed를 바꿨다. 새 0.65 req/s에서 G3/V1의 Decode는 120/128과 125/128이었다. G2/V2만 두 시작에서 통과했다. 두 배치의 Verified Goodput 차이는 작았다. G3/V1 대 G2/V2의 비율은 1.010 [95% CI 0.975, 1.048]였다. 차이의 방향은 물리 GPU 집합에 따라 달랐다. 2.5 req/s에서는 G3/V1이 두 쌍 모두 최종 p95가 낮았다. 평균 비율은 0.953 [0.951, 0.954]였다. 네 시작 모두 Decode에 실패했다. 이는 적격 배치의 우위를 입증하지 않는다.

같은 모델을 모두 상주시킨 3GPU 대조에서는 V가 D에 있을 때 전용 V 대비 최종 p95가 세 시작 모두 늘었다. 각 시작의 차이는 약 14–28%였다. P/D의 물리 GPU를 교환한 시작에서도 같은 방향이었다. 그러나 V를 P로 보낸 배치는 전용 V와 비슷하거나 빨랐다. V와 D를 분리할 실측 근거는 있다. 전용 V가 모든 Workload의 최적 배치라는 증거는 아니다.

8GPU에서 생성기 6개와 V 2개를 유지했다. 완전 분리 대 집계 생성기의 최종 p95 비율은 2.5 req/s에서 1.117 [95% CI 1.096, 1.139]였다. 5 req/s에서는 0.983 [0.960, 0.996]이었다. 각 부하에서 세 시작 모두 같은 순위를 보였다. 5 req/s의 Verified Goodput 비율은 1.115 [0.874, 1.417]이었다. 95% Decode 통과 및 품질 비열등성을 입증하지 못했다. 따라서 지연 순위의 Crossover는 관측했지만 적격 배치의 Crossover는 관측하지 못했다.

### 34B Scoring Verifier의 4GPU 대조

Llemma-7B와 Llemma Reward-34B를 두 물리 GPU 집합에서 교차했다. Beam의 폭 2와 폭 4는 별도 검색 정책이다. 같은 폭 안에서 두 배치를 비교했다. V당 KV 2 GiB를 배정했으므로 V 두 대의 총 KV는 두 배였다. 각 Arm은 같은 64문제를 모두 완료했다. [초기 4GPU 대조 그림](../pdv_feedback_aware_placement/evidence/figures/33_large_scoring_verifier_screen.png).

폭 2의 2.5 req/s에서 G2/V2 대 G3/V1의 최종 p95 비율은 0.755 [95% CI 0.588, 0.973]였다. Verified Goodput은 1.179배 [1.125, 1.239]였다. G2/V2는 62/64를 두 번 통과했다. G3/V1은 56/64와 64/64였다. 반면 G2/V2의 TBT p99는 15.88%, TPOT p95는 5.43% 늘었다. 절대 Decode는 충족했지만 상대 보호 기준은 충족하지 않았다.

같은 부하에서 Native V 평균 Queue는 GPU 0–3에서 249.462→0.022 ms, GPU 4–7에서 80.069→0.503 ms였다. Client가 관측한 동시 Branch 수가 5–8개일 때도 생성기 TBT p99는 12.934→20.658 ms와 13.250→19.841 ms였다. 기준선의 Branch 수 분포로 다시 가중해도 차이가 사라지지 않았다. 이 진단은 실제 Native Batch 또는 Kernel 시간의 원인 규명이 아니다.

0.65 req/s의 폭 2에서는 어느 배치가 더 빠른지 물리 GPU 집합에 따라 달랐다. 같은 0.65 req/s에서 폭 4를 쓰면 논리 검증 호출 수는 거의 그대로였지만 검증 후보 수가 늘었다. 폭 4의 G2/V2 대 G3/V1 최종 p95 비율은 0.786 [0.757, 0.813]이었다. 이는 모델, User QPS 및 검증 호출 수가 같아도 검증 실행 수요가 달라질 수 있는 조건이다. 폭을 바꾸는 것 자체를 품질을 보존한 방법으로 비교하지 않는다.

별도 확인에서는 새 MATH-500 128문제를 사용했다. 배치별 네 독립 서버 시작에서 G3/V1과 G2/V2의 총 V KV를 4 GiB로 맞췄다. 실제 용량은 두 배치 모두 21,760 KV tokens였다. 1 req/s, 폭 2에서 G2/V2 대 G3/V1의 최종 p95 비율은 0.983 [95% CI 0.927, 1.028]이었다. Verified Goodput은 1.013배 [0.956, 1.074]였다. TBT p99는 40.03% 늘었다. 네 번 모두 Decode 기준을 만족한 배치는 없었다.

2.5 req/s, 폭 2에서는 같은 비율의 최종 p95가 0.789 [95% CI 0.657, 0.965]였다. Verified Goodput은 0.979배 [0.918, 1.048]였다. TPOT p95는 4.09%, TBT p99는 11.54% 늘었다. G2/V2의 Decode는 114, 125, 117, 122건이었다. G3/V1은 120, 116, 123, 113건이었다. 분모는 각 128건이다. G2/V2의 정확도 차이는 +0.39%p [−1.56, +2.54]%p였다. 총 KV를 맞춰도 고부하의 최종 답변 p95 이득은 남았다. 그러나 Verified Goodput은 늘지 않았다. 상대 TBT와 반복 절대 Decode 기준에 미달했다. 품질 비열등성도 확인하지 못했다.

같은 고부하의 네 짝에서 Native V 평균 Queue는 G3/V1의 36.65–163.58 ms에서 G2/V2의 0.025–1.40 ms로 줄었다. 두 구성 모두 V 선점은 0회였다. 복제의 Queue 이득은 총 KV와 선점 차이만으로 설명할 수 없다. Queue가 줄어든 배치에서도 생성기 TBT p99는 높았다.

폭 4의 1 req/s에서는 G2/V2 대 G3/V1의 최종 p95가 0.938 [95% CI 0.906, 0.980]배였다. Verified Goodput은 1.018배 [0.982, 1.078]였다. TBT p99는 37.51% 늘었다. 두 배치 모두 네 시작의 적격 기준을 통과하지 않았다. [총 KV 일치 대조 그림](../pdv_feedback_aware_placement/evidence/figures/34_large_scoring_verifier_matched_kv.png).

긴 Token Gap의 일부는 배치보다 준비 상태와 더 밀접하게 관련됐다. 2개의 준비 요청을 쓴 3GPU 상세 진단에서 1초 초과 Gap 88개를 관측했다. 88개가 모두 같은 Worker의 Triton Top-p JIT 경고 시간대와 겹쳤다. 16개의 준비 요청을 쓴 대조에서는 두 배치 모두 1초 초과 Gap이 없었다. 짧은 Gap에 의한 Decode 실패는 남았다. 로그 해상도는 1초다. 이 결과는 `DIAGNOSTIC`이며 특정 Kernel이 모든 Tail을 만들었다는 뜻이 아니다.

## 3. 피드백만 바꾼 경우

고정 작업 대조는 각 Arm에서 생성 입력 77,541 tokens, 출력 22,211 tokens, V 입력 100,383 tokens, V 호출 168회, 후보 점수 552개를 제출했다. 입력 해시도 일치했다. CPU에서 생성된 기존 후보 결정을 이용해 V→Selection 간선만 제거했다. 완료 전에는 모든 V 호출을 기다렸다. GPU 배치와 Cache 적중은 실행 시점에 따라 달라질 수 있다.

초기 두 3GPU 배치에서 비차단 Arm의 최종 p95는 2.6–3.3% 낮았다. 두 배치의 지연 순위는 바뀌지 않았다. 상주 모델을 고정한 `(PV)(DV)(V)`의 2.5 req/s에서 전용 V의 Decode 통과는 차단 15/24, 비차단 24/24였다. D와 실행한 V는 차단 12/24, 비차단 15/24였다. 이 대조는 같은 제출 작업량에서 적격 여부가 바뀔 수 있음을 보여 준다. 실제 온라인 검색의 최적 배치나 정확도 개선을 입증하지 않는다.

같은 대조를 다른 물리 GPU에서 반복하니 Decode 효과가 뒤집혔다. 전용 V에서 차단 24/24였고 비차단 16/24 또는 15/24였다. 비차단의 최종 p95는 두 반복 모두 낮았다. 따라서 Feedback이 최종 지연에 영향을 주는 현상과, Feedback이 적격 배치를 바꾸는 현상을 별도로 판정한다.

더 큰 4GPU 대조에서는 96개 문제의 생성 및 검증 작업량을 16개 Arm에서 고정했다. 2.5 req/s의 지연 선두는 두 GPU 집합에서 모두 G3/V1이었다. 4 req/s에서는 차단 간선에 따라 지연 순위가 두 집합 모두 바뀌었다. 한 집합에서는 G3/V1에서 G2/V2로 바뀌었다. 다른 집합에서는 반대였다. 같은 제출 작업량에서 의존성이 실행 순위에 영향을 줄 수 있었다. 반복해서 같은 배치를 추천할 증거와 Live Search에서 적격인 순위의 변화는 아직 없다.

Native Priority의 실제 검색 대조는 같은 배치 안에서 수행했다. V 한 대에서는 Beam의 최종 p95가 두 시작 모두 낮아졌다. Best-of-2의 p95는 두 시작 모두 높아졌다. V 한 대와 두 대 모두에서 Verified Goodput 차이의 방향은 두 시작에서 반대였다. 실제 우선 제출은 Arm당 64회 중 1–2회였다. 이 정책의 일반적인 배치 개선 효과는 입증되지 않았다.

Verdict만 우선 제출한 새 네 짝에서는 64회 중 13–20회에 정책이 실행됐다. V의 KV가 8 GiB이면 두 짝 모두 Verdict p95가 낮았으나 최종 p95는 높았다. 16 GiB에서는 두 짝 모두 최종 p95가 5.81–11.10% 낮았다. 두 짝 모두 대화형 Verified Goodput은 늘지 않았다. 두 KV 용량에서 Decode 효과는 두 반복 사이에 방향이 달랐다. 어느 경우도 품질과 반복 Gate를 통과하지 못했다. 특정 V 응답을 앞당기면 최종 Serving이 좋아진다고 가정할 수 없다.

ThinkPRM-14B에서는 같은 12개의 고정 검색 작업을 두 4GPU 배치와 두 물리 집합에서 재실행했다. 각 Arm의 검증 출력은 131,829 tokens였다. 생성 및 검증 입력·길이 해시도 일치했다. 차단 제거는 네 쌍 모두 최종 p95를 49–55% 줄였다. 두 집합에서 G2/V2가 두 조건 모두 더 빨랐다. 피드백 의존성은 이 검증기의 지연에 크게 영향을 줬다. 그 자체로 더 효율적인 배치 또는 실제 Search에서 그만큼의 개선을 입증하지 않았다.

비차단 Arm의 요청별 G/V RPC 중첩 중앙값은 4.47–4.52초였다. 차단 Arm에서는 0초였다. 비차단에서 같은 요청의 V RPC 시간 합계와 합집합의 차이도 V 1대에서 54.56–55.14초, V 2대에서 36.18–36.32초였다. 두 변화가 동시에 발생했다. 어느 하나가 지연 감소를 설명한다고 단정하지 않는다. 이 수치에는 RPC 대기와 직렬화가 포함된다. 물리 GPU의 동시 실행 시간은 아니다.

추가 G2/V2 대조에서는 다음 생성을 먼저 시작하되 같은 요청의 V 호출을 직렬로 유지했다. GPU 0–3의 완전한 재실행과 GPU 4–7에서 각각 최종 p95는 117.592초와 119.259초였다. V 호출끼리도 동시에 실행하면 각각 56.991초와 58.129초였다. 완전히 차단한 Arm은 각각 126.941초와 128.136초였다. 모두 같은 12건과 검증 HTTP 168회를 완료했다. 요청별 G/V RPC 중첩은 직렬 V와 동시 V에서 약 4.5초로 유지됐다. V끼리의 RPC 중복은 0초에서 약 36초로 증가했다. 이 대조는 생성만 앞당기는 효과와 V 동시성의 효과를 구분한다. 새로운 실제 검색의 성과는 아니다.

추가 Scoring Replay는 4 req/s에서 짝수 Round의 V 의존성만 제거했다. 같은 작업량에서 두 GPU 집합 모두 차단 시 G2/V2, 일부 및 전체 해제 시 G3/V1의 p95가 짧았다. 첫 Scoring 대조에서 GPU 집합별 순위 변화 방향이 달랐다는 점과 구분한다. 새 대조도 차단 및 일부 해제에는 적격 배치가 없었다. 전체 해제는 새 Score가 없어도 고정 후보를 사용한다. 실제 검색의 배치 개선으로 해석하지 않는다.

## 4. 비용 모델의 입력과 한계

보정에는 초기 MATH-500의 33개 실제 Cohort와 독립 서버 시작 15회를 사용했다. 측정 구간의 합은 5,093.47 GPU-seconds였다. 이 값은 런타임 시작과 종료를 포함한 예약 시간이 아니다. Held-out에서는 도착 시간과 문제 집합이 일치한 배치끼리 비교했다. 관측한 미래 Feedback Stall, 정답 또는 후보 토큰을 모델 입력으로 쓰지 않았다.

M0는 P/D/V의 단계 비용 대조다. M1–M3는 부하, 동시 실행 및 통신·메모리 Feature를 차례로 더한다. M4는 보정 Trace에서 검색별 차단 검증의 수와 비중을 추가한다. 요청마다 달라지는 미래 DAG를 입력하지 않는다. M5는 Gap 초과 위험을 보정한다. 모든 모델은 같은 배치 후보 집합을 평가한다. 실제 적격 배치가 없으면 Regret을 계산하지 않는다. 모델이 모든 배치를 거절하는 것을 우수한 Goodput으로 계산하지 않는다. 이 Optimizer 검증은 기본 7B PRM에 한정한다. 34B Scoring V, ORM, ThinkPRM으로 모델이 일반화됐다는 뜻은 아니다.

이 모델의 단계 비용은 Native Host Service의 추정치다. 전체 P/D/V에 대해 적격 물리 GPU Service Demand를 얻지 못했다. P와 V의 예열 후 Nsight 대조도 5% 오버헤드 기준을 통과하지 못했다. D는 Graph ON과 Eager 계측이 모두 실패했다. 해당 진단의 Kernel 수치는 최종 배치 비교에 넣지 않았다.

NIXL 없는 독립 생성기 Microbenchmark에서는 일부 조건을 계측할 수 있었다. APC를 끈 긴 입력의 Prefill+첫 토큰은 배치 16에서 Kernel 합집합 중앙값 257.834 ms였다. Prefix 적중률 99.22%의 Decode 대조는 배치 16과 32개 출력 토큰에서 231.748 ms였다. Scoring V는 긴 입력 배치 16에서 171.14 ms였다. 이 셋은 서로 다른 입력, 출력과 배치 구성을 사용한다. 합산해서 Live Search의 역할별 물리적 비율을 추정하지 않는다.

보정 자료만 사용한 고정 Replay 시뮬레이터도 대조했다. 간선을 쓰지 않은 모델의 최종 p95 절대 백분율 오차 중앙값은 321.24%였다. 간선을 사용한 모델은 321.32%였다. 역할별 가상 Slot만으로 Native Continuous Batching을 모사하지 못했다. 이 결과는 `SIMULATED`이며 실제 배치 개선이 아니다.

### Optimizer 비교: 기본 Native 모드의 Held-out

기본 모드의 22개 셀 가운데 19개에는 모든 관측 시작의 Decode 기준과 양의 Verified Goodput을 충족한 배치가 없었다. Regret은 남은 3개에서만 계산했다. 부적격 배치 선택이나 보류는 그 3개에서 Goodput 0으로 처리했다. 이 표의 적격은 배치 모델의 평가 기준이다. 최종 품질 및 3회 재현 Gate와 같지 않다.

| Optimizer | 후보 수/셀 | 보정 비용 | 최종 p95 오차 중앙값 | Regret 중앙값 / 최댓값 | 세 적격 셀의 평균 Verified Goodput (답변/s) | 적격 선택 |
|---|---:|---|---:|---|---:|---:|
| Fixed Dedicated V | 2–5 | 같은 측정 집합 | — | 100% / 100% | 0.143 | 1/3 |
| Equal Phase Slots | 2–5 | 추가 측정 없음 | — | 0% / 100% | 0.484 | 2/3 |
| Phase Demand Proportional | 2–5 | 같은 보정 집합 | — | 100% / 100% | 0 | 0/3 |
| TriInfer-style Partial Proxy | 2–5 | 같은 보정 집합 | — | 100% / 100% | 0.137 | 1/3 |
| TriInfer-style SLO Envelope | 2–5 | 같은 보정 집합 | — | 100% / 100% | 0 | 0/3 |
| M0: 단계 비용 | 2–5 | 같은 보정 집합 | 5.44% | 100% / 100% | 0 | 0/3 |
| M1: QPS 및 대기 | 2–5 | 같은 보정 집합 | 19.53% | 100% / 100% | 0 | 0/3 |
| M2: 상주 관계 | 2–5 | 같은 보정 집합 | 24.30% | 100% / 100% | 0 | 0/3 |
| M3: 통신 및 메모리 | 2–5 | 같은 보정 집합 | 23.85% | 100% / 100% | 0 | 0/3 |
| M4: M3 + Feedback | 2–5 | 같은 보정 집합 | 23.75% | 100% / 100% | 0 | 0/3 |
| M5: Gap 노출 | 2–5 | 같은 보정 집합 | 23.75% | 100% / 100% | 0 | 0/3 |
| M6: Worker 준비 + Feedback | 2–5 | 같은 보정 집합 | 6.13% | 100% / 100% | 0.143 | 1/3 |
| M7: Worker 준비, Feedback 제외 | 2–5 | 같은 보정 집합 | 5.90% | 100% / 100% | 0.143 | 1/3 |

공유 보정 집합의 비용은 앞서 기록한 5,093.47 GPU-seconds다. CPU 모델 학습은 약 6 ms였다. 오차는 실제로 측정한 각 셀의 후보에 대해 계산했다. 이 집합에서 단순 균등 배분의 적격 선택이 더 많았다. 적격 셀이 3개뿐이므로 균등 배분의 일반적 우위를 입증하지 않는다. M4의 작은 지연 오차 차이는 선택을 개선하지 않았다. M6 및 M7도 같은 수의 적격 배치를 선택했다. 시험한 Feedback Feature의 독립 이득은 확인되지 않았다.

별도 Batch Invariance의 Held-out 셀은 3GPU 두 개와 4GPU 두 개였다. M3에서 M4로 바꾸면 최종 p95 오차 중앙값은 62.26%에서 62.23%였다. 네 셀 모두 적격 배치가 없었다. Regret은 정의하지 않았다. 기본 모드의 오차 및 적격 배치 통계와 합치지 않는다.

## 비교 경계

[FastTTS](https://arxiv.org/html/2509.00195v2), [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong), [SpecScale](https://arxiv.org/abs/2609.39334)은 검증·검색을 이미 최적화한다. 이 연구의 관심은 같은 검색 예산에서 P/D/V를 어디에 상주시킬지다. 검증이 다음 생성을 차단한다는 사실을 신규라고 주장하지 않는다.

공개 SPEX의 SGLang 실행에서 Sync와 Spec을 같은 문제 64건에 비교했다. 최종 p95는 15.472초에서 13.642초로 줄었다. 정답은 30건에서 35건으로 늘었다. 확장 후보 수는 1,565개에서 2,667개로 늘었다. 서버 시작은 한 번이다. 원본 경로는 비스트리밍이므로 Decode SLO는 비교하지 않았다. 같은 검색 예산과 같은 Runtime을 유지하는 아키텍처 효과로 해석하지 않는다.

공개 SPEX의 검색을 Native에 연결해 두 GPU 집합에서 Sync, Spec 및 Spec + D-local Append를 비교했다. Append는 Spec 대비 NIXL Counter를 53.5–57.0% 줄였다. 그러나 Sync의 최종 p95는 19.805초 및 20.708초였다. Append는 24.230초 및 26.876초였다. Sync는 Decode 32/32 및 31/32를 통과했다. Append는 29/32 및 22/32로 실패했다. 이 결과는 원본 SPEX 전체의 재현이 아니라 같은 공개 검색을 이용한 Native 연결 대조다.

[TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)는 단계 비용, SLO 처리량, 메모리, 실제 Replay를 함께 사용한다. 이번 비교는 템플릿과 배분 원리 일부를 구현한 대조다. 원본 TriInfer 전체를 실행한 성능이 아니다.

[HeteroReason](https://research-information.bris.ac.uk/ws/portalfiles/portal/498302702/MICRO_26_HeteroReason_CR.pdf#page=6)은 검증 피드백으로 생기는 대기와 단계 간 중첩을 이미 다룬다. FPGA Draft Decode와 GPU의 검증 및 Target Refinement를 분리한다. 이번 대조는 같은 H100 예산에서 기존 검색을 유지한 배치 비교다. 피드백 유휴나 별도 V 자체를 최초라고 주장하지 않는다.

## 5. 독립 판정

| 연구 가설 | 증거 | 강한 대조 | 결과와 한계 | 판정 |
|---|---|---|---|---|
| 전용 V Worker | 3GPU 상주 모델 고정 및 V 라우팅, 실제 Semantic Beam | Agg PDV 및 P 공유 V | D 공유를 피할 근거가 있다. P 공유도 빠른 조건이 있었다. 전용 V의 범용 적격 우위는 없다. | GO_PHENOMENON_ONLY |
| Hybrid PDV 배치 | 3/4/6/8GPU 실제 Online, H100의 8GPU 부하별 순위 교차 | 집계 생성기 + 전용 V, 완전 PDV | 8GPU에서 고정 배치의 지연 순위가 부하에 따라 바뀌었다. 두 부하 모두 적격 Crossover는 아니다. | GO_PHENOMENON_ONLY |
| 검증 강도에 따른 배치 | Scoring PRM, ORM, 큰 Scoring V, 생성형 V의 실제 실행 | 같은 총 KV의 V 복제와 단일 V | 34B의 2.5 req/s에서 복제가 p95를 21.09% 줄였다. 저부하의 차이는 작았다. 고부하에서도 적격 Goodput의 우위를 입증하지 못했다. | HOLD_MORE_EVIDENCE |
| Feedback-specific Crossover | 제출량 고정 Scoring 및 ThinkPRM Replay | 같은 배치·같은 입력의 차단 Arm | 단순 호출 수로 설명되지 않는 지연 차이는 있다. 적격 배치의 순위가 같은 방향으로 바뀐다는 증거는 없다. | HOLD_MORE_EVIDENCE |
| Feedback-aware Cost Model | 기본 모드 Held-out 및 독립 OOD 대조 | TriInfer-style Proxy, 균등 배분, M3·M7 | 시험한 Feedback Feature로 적격 선택 또는 Regret을 개선하지 못했다. | NO_GO_INCREMENTAL |
| 새 PDV Architecture | Native의 Priority와 공개 SPEX 검색 연결 | 같은 Native 스케줄러 OFF, Native Sync, KV Budget 확대 | 일부 V 지연 또는 전송은 줄었다. 같은 품질 및 절대 Decode 기준의 반복 온라인 이득은 입증하지 않았다. | NO_GO_ONLINE_BENEFIT |
| 도메인 간 일반화 | 과학과 코딩의 Skywork ORM 실제 배치 | 같은 도메인의 전용 V | D 공유 V의 RPC p95는 두 도메인에서 더 길었다. 적격 성능과 품질 보존에는 반복이 부족하다. | HOLD_MORE_EVIDENCE |

## 한계와 다음 실험

- 각 Live 배치의 물리 GPU-seconds 비율은 확정하지 못했다. 적격 단독 계측과 Native Sequence 시간은 전체 Live GPU 활성과 구분했다. 7B 이상 생성기에서의 V-heavy 결과는 최종 답변의 Client 경로에 관한 것이다.
- Qwen3-30B-A3B와 7B PRM의 2GPU 실행은 선별에 그쳤다. 해당 대조의 Decode 통과는 1/32건과 0/32건이었다. 72B Scoring V의 TP 배치와 6/8GPU의 대형 Verifier 일반화는 `NOT_MEASURED`다. Qwen3-8B에서 수행한 6/8GPU 배치 비교를 이 모델에 전용하지 않는다.
- 과학과 코딩에서 V의 배치에 따른 RPC 패턴은 관측했다. 모델 품질, 적격 배치, 독립 반복은 수학과 같은 수준으로 검증하지 못했다. LiveCodeBench의 숨은 테스트와 GPU Verifier가 고른 정답의 일반화는 `NOT_MEASURED`다.
- SpecScale의 공식 실행 결과는 얻지 못했다. 공개 SPEX의 원본 SGLang 실행과 Native 연결 대조는 서로 다르다. 두 결과를 같은 Runtime의 성능 차이로 취급하지 않는다.

### 후속 연구 권장 순서

전용 V를 무조건 추가하기보다, V의 KV 예산을 먼저 맞춘 Hybrid 배치를 우선한다. ThinkPRM에서는 배치를 유지한 채 KV만 늘려 대기와 선점을 줄였다. 34B Scoring V에서는 총 KV를 맞춰도 복제가 Queue와 일부 고부하 지연을 줄였다. 그러나 생성기 보호 기준을 충족하지 못했다. 다음에는 V KV와 생성기 복제 수의 영향을 분리한다. 같은 총 V KV의 단일 V, 복제 V, P 공유를 비교한다. 관측 Context 분포와 Critique 길이로 KV 압력을 예측한다. 실제 미래 점수를 Feature로 사용하지 않는다.

그 뒤에도 Feedback-critical Verdict가 늦으면, 일반 Critique와 다른 실행 기한을 주는 구조를 검사한다. 가장 강한 대조는 단순 KV 증설과 Native 배치 튜닝이다. 고정 Replay의 비차단 이득은 개선 가능성의 범위를 보여 준다. 실제 검색의 후보를 미리 알 수 없으므로 그대로 사용할 수 없다. 다음 방법은 낭비된 검증과 생성, SLO, 품질을 모두 실제 Online에서 측정해야 한다.

## 원자료와 재현

표 44개와 그림 34개를 생성했다. 게시한 원자료 3,168개는 원본과 바이트 수 및 SHA-256이 일치했다. 큰 Capture 및 Profiler SQLite 등 10개는 서버 원본의 경로와 해시만 남겼다. [반출 검증 영수증](../pdv_feedback_aware_placement/evidence/raw/archive_verification.json), [원자료 원장](../pdv_feedback_aware_placement/evidence/raw/raw_receipts.json).

- [실험 계약](pdv_feedback_aware_placement_poc_spec.md)
- [Workload와 품질](pdv_verifier_search_workload_characterization_summary.md)
- [검증 강도](pdv_verification_intensity_discovery_summary.md)
- [피드백 간선 대조](pdv_feedback_dependency_phenomenon_summary.md)
- [동시 실행과 Profiling](pdv_native_interference_cost_profiling_summary.md)
- [배치 Crossover](pdv_qps_placement_crossover_summary.md)
- [비용 모델과 대조](pdv_feedback_aware_cost_model_summary.md)
- [Held-out 배치 선택](pdv_placement_optimizer_heldout_summary.md)
- [6/8GPU 확대](pdv_large_gpu_scaling_summary.md)
- [선행연구 조사](pdv_feedback_aware_prior_art_summary.md)
- [실행 명령 및 원자료](../pdv_feedback_aware_placement/README.md)
