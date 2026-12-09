# 동일 2GPU의 여섯 PDV 배치 Motivation 사례

약 3,000 Token의 실제 보고서 입력으로 부하와 답변 길이를 바꿨다.
세 조건 모두에서 P/DV가 두 지표 중 하나라도 전체 1위인 사례는 없었다.
반복 Beam8에서는 P/DV가 두 지표 모두 가장 느렸다.
PV/D는 여섯 본 비교 모두에서 TPOT p95가 가장 낮았다.
TTFT p95의 최선은 PD/V 다섯 조건과 Agg 한 조건으로 갈렸다.
이 결과는 끝까지 완료한 답변의 사용자 SLO나 보편적인 배치 순위를 입증하지 않는다.

이 연구는 배포 Selector가 아니라 내부 토큰 지연을 비교한다.
각 조건에 Agg DP2, P/DV, PV/D, PD/V를 등록했다.
조건 안에서는 H100 두 대, 모델 Revision, 입력, 도착 Trace, Search 및 생성 상한을 맞췄다.
조건 사이에서는 부하, 작업량 및 물리 GPU 집합이 다를 수 있다.
모든 비교에서 Native vLLM 0.32.0+cu129를 사용했다.
새 비교에서 Generator의 Native Prefix Cache를 켰다.
P/DV와 PV/D는 P와 D 모두에서 이 설정을 썼다.
Scoring PRM의 Prefix Cache는 네 배치 모두 끄고 비교했다.
NIXL P→D 전송은 Prefix Cache Hit와 별도로 기록했다.
같은 설정이 같은 Hit Rate를 뜻하지는 않는다.
캐시 정책을 바꾼 실험으로 해석하지 않는다.

## 측정 해석

TTFT는 완료 요청에서 가장 먼저 나온 내부 Candidate의 첫 토큰 시간이다.
TPOT는 완료 요청의 두 토큰 이상 내부 Branch를 한데 모아 계산했다.
이 값은 사용자에게 실제 Streaming한 토큰의 지연이 아니다.
실패 요청에 임의의 지연 값을 넣지 않았다.
각 Arm의 완료 및 유효 검증 수를 함께 보고한다.
불완전한 Arm의 p95는 완료 요청에 한정한 값이다.
이 Arm을 전체 Serving의 승자로 승격하지 않는다.

표의 Workload 이름은 탐색 목표다.
긴 입력 또는 많은 검증 Token만으로 GPU Service Demand 비중을 단정하지 않는다.
분리 배치의 P, D, V Host 경로에는 RPC와 Native 대기가 포함된다.
Agg 및 PD의 P와 D는 Host 경로에서 분리하지 못했다.
이 연구는 TTFT와 TPOT만으로 최종 답변 지연, 품질 또는 지속 Goodput의 최적 배치를 주장하지 않는다.

## 비교표

셀 단위는 **TTFT p95 (ms) / TPOT p95 (ms/token)** 다.
굵은 수치는 각 지표의 최솟값이다. 검증 완료가 부족하면 별도로 표시한다.

| 사례 | 모델·Workload | Offered QPS · N | Agg DP2 | P/DV | PV/D | PD/V |
|---|---|---:|---|---|---|---|
| 1. Prefill 증가 탐색 | M1 · MultiHiertt · BoN2 | 2.50 · 64 | 228.293 / 12.924 | 253.671 / 17.387 | 277.177 / **9.254** | **122.100** / 11.577 |
| 2. D와 V 부담 | M1 · MATH 개발 · Beam8/K1 | 1.95 · 512 | **125.396** / 20.888 | 8,640.389 / 26.836† | 265.884 / **11.014** | 162.352 / 12.051 |
| 3. D 중심 | M1 · MATH-500 · Beam4/K4 | 2.50 · 64 | 80.491 / 11.706 | 160.499 / 13.980 | 158.638 / **8.867** | **65.936** / 9.437 |
| 4. 긴 P 입력과 반복 V | M1 · MultiHiertt · Beam4/K1 | 1.20 · 32 | 233.866 / 22.974 | 281.723 / 23.962 | 337.133 / **8.643** | **172.164** / 9.816 |
| 5. 생성형 V 중심 | Qwen3-8B + ThinkPRM-1.5B · MATH · Beam2/K4 | 0.32 · 32 | 70.890 / 13.502 | 173.182 / 15.407‡ | 133.913 / **7.585** | **59.098** / 7.634 |
| 6. 긴 P 입력과 D 작업 | M1 · MultiHiertt · BoN4 | 2.00 · 32 | 246.983 / 17.963 | 297.652 / 24.072 | 281.200 / **10.519** | **143.883** / 12.468 |

M1은 Qwen3-8B와 Qwen2.5-Math-PRM-7B다.
† 사례 2의 P/DV에서 507/512건을 완료하고 유효하게 검증했다.
다른 세 배치는 각각 512/512건이었다.
‡ 사례 5의 P/DV는 서버 연결 종료 한 건으로 31/32건을 완료하고 검증했다.
나머지 사례 5의 세 배치는 각각 32/32건이었다.
표의 24개 Arm 모두 Warm/JIT 자격을 충족했다.
두 예외를 제외한 22개 Arm은 모든 요청을 완료하고 검증했다.
사례 2와 3은 각각 [기존 4배치 장기 실측](https://github.com/jyssys/MLLM-EP/blob/eab0177dac9c34272d35fcb0241195993d87125d/poc_flashvep/reports/pdv_intermediate_workload_online_placement.md)과 [기존 4배치 개발 비교](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_two_gpu_asis_tobe_summary.md)의 Raw Trace를 다시 읽은 결과다.

## 새 입력과 통제

[MultiHiertt](https://aclanthology.org/2022.acl-long.454/)는 실제 보고서의 문단과 복수 표를 사용하는 수치 추론 자료다.
[공개 원본 Revision](https://huggingface.co/datasets/yilunzhao/MultiHiertt/tree/f18473da528dede3d9ce2274366d9ee8102ea0fd)의 Dev Split에서 전체 공개 문단과 표의 셀을 사용했다.
Padding, 정답 기반 Evidence 선택, 지연용 Sleep을 넣지 않았다.
초기 Generator 입력이 2,400 Token 이상이고 4,096 Token의 검증기 Context에 생성 여유를 포함해 들어가는 문제를 선택했다.
문제 문장으로만 나눈 Warm-up과 본 계측은 서로 겹치지 않는다.
N32의 32개 보고서 본문은 Warm-up 본문과도 겹치지 않는다.
N64는 고유 보고서 본문 60개를 썼다. Warm-up 본문과 겹치는 요청은 3/64건이다.
이 중복을 포함한 Open-loop Trace도 네 배치에서 같다.
공식 DocMath-Eval의 데이터 다운로드는 접근 제한으로 실행하지 못했다.

## 확인된 비교와 한계

**사례 1, 긴 입력이 P/DV의 승리를 보장하지 않았다.**
초기 Generator 입력은 평균 3,036.844 Token이었다. p95는 3,332.85 Token이었다.
한 요청에서 최종 단계에 후보 두 개를 검증했다.
P/DV의 평균 노출 P 경로는 95.167ms였다. PV/D는 125.247ms였다.
두 배치 사이에서 P/DV의 TTFT p95가 더 짧았지만 최선은 PD/V였다.
P/DV의 평균 노출 D 경로는 5,322.116ms였다. PV/D는 3,139.448ms였다.
두 배치의 수신 NIXL 바이트는 각각 29,311,893,504였다.
P만 분리한 장점이 D–V 동시 실행과 전송 비용을 보상하지 못한 결과와 일치한다.
P가 전체 경로를 지배하는 Workload를 만들었다고 볼 수 없다.

| 사례 1의 추가 조건 | Offered QPS · N | Agg DP2 | P/DV | PV/D | PD/V |
|---|---:|---|---|---|---|
| 같은 일반 BoN2 | 4.00 · 64 | 233.639 / 16.953 | 308.554 / 25.794 | 290.014 / **10.196** | **134.264** / 15.467 |
| 간결한 답을 요청한 BoN2 | 4.00 · 32 | 212.823 / 13.982 | 257.718 / 18.729 | 274.216 / **9.421** | **125.374** / 12.872 |

두 대조에서도 모든 Arm이 Warm/JIT 자격을 얻고 전 요청의 검증을 완료했다.
간결한 답 조건에서 생성 상한 384 Token은 유지했다.
실제 최종 답변 길이 중앙값은 배치별 175–184 Token이었다.
같은 4.00 req/s의 일반 BoN2에서는 329.5–333 Token이었다.
간결한 답 조건의 고유 문제 수와 관측 길이가 다르다.
따라서 이 차이를 지시문 하나의 인과 효과로 해석하지 않는다.
세 조건에서 PD/V가 TTFT, PV/D가 TPOT의 1위였다.
P/DV가 두 지표 중 하나라도 전체 등록 배치에서 1위인 조건은 발견하지 못했다.

**사례 2, 반복 검증이 있는 조건에서 P/DV가 두 지표 모두 불리했다.**
P/DV의 Native D Queue 평균은 5,046.037ms였다. PV/D는 18.975ms였다.
G 생성량과 V 후보 수는 비슷했다.
작은 노출 V 비율은 V 부하가 작다는 증거가 아니다.
P/DV에서 앞선 D가 늦어지면 후속 검증 제출도 밀린다.
원자료에는 P/DV의 완료 실패 다섯 건도 남아 있다.
이 다섯 건을 가장 느린 쪽에 둔 TTFT p95 민감도는 8,688.066ms였다.

**사례 3, PV/D의 이득은 TPOT에 한정됐다.**
PV/D의 TPOT p95는 8.867ms/token으로 가장 낮았다.
TTFT p95는 158.638ms였다. PD/V의 65.936ms보다 길었다.
요청당 검증 그룹 수는 사례 2보다 작았다.
D 격리의 이득과 최초 P→D 경로의 비용이 공존하는 결과다.
TTFT 차이를 KV 전송 하나의 인과 효과로 보지는 않는다.

**사례 4, PV/D의 TTFT는 가장 길었다. TPOT는 가장 짧았다.**
초기 입력 평균은 3,021.656 Token이었다.
반복 검증이 요청당 V 입력 약 120,553–121,334 Token을 발생시켰다.
PV/D의 Native V Queue 평균은 10,555.743ms였다. PD/V는 9,045.769ms였다.
PV/D는 PD/V보다 TTFT p95가 95.82% 길고 TPOT p95가 11.95% 짧았다.
D를 격리해도 P와 V가 같은 GPU에서 경쟁할 수 있다.
실측은 그런 Trade-off와 일치한다. 큐 차이만으로 물리적 간섭량을 계산하지 않는다.
두 분리 배치에서 관측한 Host V 경로는 P 경로보다 길었다.
이 조건이 균형 잡힌 물리 P/V 수요를 보였다는 뜻은 아니다.

**사례 5, PD/V는 Agg 대비 두 지표를 줄였지만 TPOT의 전체 1위는 아니었다.**
PD/V의 TTFT p95는 Agg보다 16.63% 짧았다. TPOT p95는 43.46% 짧았다.
PV/D의 TPOT p95가 PD/V보다 0.049ms/token 짧았다.
한 번의 N32 비교에서 이 작은 차이를 재현된 우위로 보지 않는다.
V Critique는 요청당 평균 약 11,934–12,963 Token이었다.
평균 노출 V 경로는 PD/V 18.604초, PV/D 19.892초, Agg 43.461초였다.
기존 BoN2 기록은 64건 중 50–57건만 유효하게 검증했다.
새 비교에서는 같은 모델의 4,096 Token Critique 상한과 별도 Verdict를 네 배치에 적용했다.
새 Search와 기존 Search로 계산량을 줄인 효과를 직접 비교하지 않는다.
유효한 Verdict는 최종 답변 정확도와 다른 지표다.

**사례 6, PD/V는 상대적으로 불리한 TPOT만 보였다.**
긴 입력에서 BoN4는 요청당 평균 1,539.594–1,560.000 G Token을 생성했다.
검증은 마지막에 한 번 실행했다. 후보는 요청당 네 개였다.
예상과 달리 PD/V가 TTFT p95에서 가장 짧았다.
PV/D는 TPOT p95가 10.519ms/token이었다. PD/V의 12.468ms/token보다 짧았다.
이 부하에서 하나의 PD Worker가 불리하다는 양쪽 지표 근거는 확보하지 못했다.
이 결과를 더 높은 부하로 일반화하지 않는다.

## 실제 실행 작업량

아래 범위는 서로 다른 네 배치에서 얻은 배치별 통계의 범위다.
분포의 최솟값과 최댓값이 아니다.
전체 G 생성량에는 나중에 버린 Candidate를 포함한다.
V 입력은 후보별 입력의 합이다. P 입력과 같은 Token을 여러 번 세는 경우가 있다.
각 Token 종류를 더해서 물리 GPU 요구량을 만들지 않는다.

| 사례 | 초기 G 입력 p50 / p95 (Token) | 최종 G 출력 p50 (Token) | 전체 G Token/요청, 평균 | V 그룹/요청, 평균 | V 후보/요청, 평균 | V 입력 Token/요청, 평균 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3,008 / 3,332.85 | 326–334 | 651.45–660.59 | 1 | 2 | 6,739.45–6,748.91 |
| 2 | 80 / 321 | 551.5–562 | 2,059.04–2,066.53 | 6.98–6.99 | 62.82–62.95 | 14,582.81–14,651.54 |
| 3 | 82 / 251.05 | 556–570 | 1,154.08–1,195.34 | 2.98–3.00 | 6.98–7.00 | 2,485.95–2,550.11 |
| 4 | 2,999.5 / 3,293.95 | 357–372 | 1,486.50–1,517.19 | 6.97–7.00 | 38.16–38.41 | 120,553.19–121,334.25 |
| 5 | 88 / 201.55 | 572–684 | 1,162.94–1,260.88 | 2.97–3.00 | 6.97–7.00 | 3,166.56–3,259.72 |
| 6 | 2,999.5 / 3,293.95 | 339.5–362 | 1,539.59–1,560.00 | 1 | 4 | 13,658.53–13,679.19 |

## 판정과 범위

| 가설 | 판정 |
|---|---|
| 1. Prefill 부담에서 P/DV 유리 | 미입증. 긴 입력 대조 세 조건에서 전체 1위가 아니었다. P가 지배하는 경로는 확보하지 못했다. |
| 2. D와 V 부담에서 P/DV 불리 | 두 지표에서 관측. P/DV는 완료 손실도 있었다. |
| 3. D 중심에서 PV/D 유리 | TPOT만 관측. TTFT는 PD/V와 Agg보다 길었다. |
| 4. 긴 P 입력과 반복 V에서 PV/D 불리 | TTFT만 관측. PV/D의 TPOT는 가장 짧았다. |
| 5. 생성형 V 중심에서 PD/V 유리 | Agg 대비 두 지표 개선. 전체 후보에서는 TTFT만 1위였다. |
| 6. 긴 P 입력과 D 작업에서 PD/V 불리 | 전체적인 불리함은 미입증. PD/V의 TTFT가 가장 짧았고 PV/D의 TPOT가 더 짧았다. |

신규 실험은 2GPU의 여섯 Scope에서 3.144 GPU-hours를 예약했다.
GPU Kernel Active Time을 측정한 값이 아니다.
추가 N128 검증은 하지 않았다.
빠른 Screening의 범위를 넘는 보편적인 순위나 최종 Reasoning 성능은 미검증이다.
기존 Method IV는 다음 Scope를 시작하는 Dispatcher만 보류했다.
이미 기동한 Native 비교는 끝까지 실행했다.
이후 GPU를 반환하고 같은 Lock과 실행 계획에서 재개한다.

## 발표 자료

[TTFT PNG](../pdv_six_placement_motivation/artifacts/figures/ttft_p95.png) · [TTFT vector PDF](../pdv_six_placement_motivation/artifacts/figures/ttft_p95.pdf)

Figure 1. Internal first-token latency across six workloads. Each panel compares matched open-loop offers on the same two GPUs.

[TPOT PNG](../pdv_six_placement_motivation/artifacts/figures/tpot_p95.png) · [TPOT vector PDF](../pdv_six_placement_motivation/artifacts/figures/tpot_p95.pdf)

Figure 2. Internal candidate time per output token across the same six workloads. Panel scales are independent. Counts on hatched bars report verified replies over offered requests.

[2GPU Host RPC Timeline](../pdv_six_placement_motivation/artifacts/figures/pdv_host_rpc_timeline.html)

Timeline. The same first eight completed and verified request indices in Case 2, shown across placements. Marks are Host RPC intervals on assigned GPU endpoints. Gaps are not measured idle time.

[원본 CSV](../pdv_six_placement_motivation/artifacts/six_cases.csv) · [Native 실행 및 예약 기록](../pdv_six_placement_motivation/artifacts/receipts.json) · [재현 방법](../pdv_six_placement_motivation/README.md)
