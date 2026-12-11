# SD-PDV Phase VI — Causal Motivation and D/V Locality

## Executive summary

**검증한 온라인 배포에서는 D/V locality를 유지하는 쪽이 스트리밍 SLO에 유리했다. 이유를 순수 GPU 간 전송 지연 하나로 설명할 수는 없다.**

| Motivation | 증거 수준 | 결론 |
|---|---|---|
| 통신 경계 | `CONDITIONAL_COMMUNICATION_MOTIVATION` | DFlash와 EAGLE3의 특정 고정 길이에서 반복 호스트 메시지가 초기 KV handoff를 넘었다. 장문 입력·짧은 출력에서는 초기 KV가 더 컸다. |
| Raw peer DMA 및 전체 인과 분해 | `HOLD_MEASUREMENT` | 적격 긴 요청에서 순수 메시지 경계는 Generation의 약 1–2%였다. Target의 반복 동기 대기는 더 컸지만, 순수 feature 전송과 기존 GPU 실행 대기는 모두 분리되지 않았다. |
| Draft 전용 GPU 활용 | Qualified physical measurement | 3GPU DFlash 2PV/1D에서 Target 활성 시간의 82.7% 동안 Draft kernel이 유휴였다. 고정 부하의 4→6GPU에서는 이 비율이 70.91%→49.77%로 낮아졌다. 관측하지 못한 Target 쪽 readiness는 별도다. |
| Architecture 선택 | Qualified online serving | DFlash K15에서 Native P/DV가 Graph PV/D보다 높은 SLO-goodput을 보였다. Agg와 Native P/DV 사이에서는 TTFT와 TPOT에 서로 다른 이점이 있었다. |
| SD-specific 서비스 수요와 배치 | Qualified physical + matched sustained serving | EAGLE3의 K만 바꿔도 Draft/Verify 물리 수요가 달라졌다. 같은 3GPU 지속 부하에서 시험한 AR 배치는 모두 부적격이었고 DFlash K15의 2P/1DV는 98.2%를 충족했다. K만으로 배치 순위가 역전됐다는 뜻은 아니다. |

새로운 배치 최적화 Method의 우위를 실험한 것은 아니다. 결과는 Qwen3-8B, 고정한 Runtime, 단일 H100 호스트 및 검증한 요청 분포에 한정한다.

적격 host 짝 비교는 18개 조건의 1,230쌍이다. 추가 17개 조건의 2,592쌍은 Diagnostic이다. 물리 capture 23개를 분석했다. 16개가 적격이고 7개가 Diagnostic이다. 별도 capture 1건은 실행 전 window guard를 넘지 못했다. 같은 TP Target AR 출력 대조 76개 cohort의 3,184건은 모두 일치했다. 이 수는 비교 실행 합계이며 고유 prompt 수가 아니다. Prompt contract가 달랐던 참조 2건은 출력 비교에서 제외했다.

## 연구 질문

Speculative Decoding의 반복 D/V loop를 같은 worker group에 유지하는 편이 언제 유리한가? 이 실험은 모델 경계를 따라 나누는 PV/D의 장점을 유지하면서, round별 원격 대기의 비용을 검증한다. 새로운 Scheduler나 Architecture Optimizer를 구현하지 않았다.

Phase I–V의 결과를 수정하지 않았다. Phase V의 3GPU DFlash K15 LongBench 대조에서 PV/D의 committed-token throughput은 Native P/DV와 비슷했다. 그러나 PV/D는 639/1,280건만 SLO를 충족했다. Native P/DV는 1,277/1,280건을 충족했다. 그 결과는 원격 통신, Target 실행과 대기, Draft queueing의 개별 효과를 분리하지 못했다. Phase VI는 이 구분을 우선했다.

## 실험 계약

- Target: `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- EAGLE3: `AngelSlim/Qwen3-8B_eagle3`, revision `9629dfce7a4a10564dd48d3e5485c3976095653c`.
- DFlash: `z-lab/Qwen3-8B-DFlash-b16`, revision `9b41424b7109f9c5413454f481b09a82b85333f4`.
- Runtime: vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1, BF16. Main comparison은 APC OFF, Native Chunked Prefill과 CUDA Graph를 유지했다.
- Hardware: 한 호스트의 H100 SXM 80 GB 8대. 각 실험은 별도 물리 GPU 집합을 예약했다. TP rank와 독립 serving worker를 구분했다.
- Fixed-length probe는 LongBench의 실제 token을 잘라 사용했다. Padding으로 길이를 맞추지 않았다. Natural EOS 비교는 별도다.
- 일반 serving은 고정한 Open-loop 도착 trace를 재사용했다. 일부 길이 및 물리 대조는 사전 지정한 등간격 Open-loop 도착을 사용했다. 서로 다른 arrival contract는 같은 비교 cell에 넣지 않았다.
- 기본 SLO: TTFT ≤5 s, TPOT ≤33 ms/token, 요청별 positive burst gap p95 ≤150 ms, E2E ≤5 s + 허용 output token 수 ×33 ms. 정상 완료가 필요하다. 배치 선택의 적격 기준은 전체 요청의 90% 이상이다. 실패와 미완료는 분모에 남겼다.
- TPOT는 첫 token과 마지막 token 사이를 확정 token 간격 수로 나눈다. 같은 burst 안의 0 간격은 positive burst gap에 넣지 않는다. SLO-goodput 분모는 첫 예정 도착부터 마지막 완료까지다. 이 시간은 offered-QPS 도착 구간과 다르다.

계측은 요청 ID, Target lane, message sequence, GPU UUID 및 CUDA correlation으로 연결했다. Host marker는 같은 호스트의 `CLOCK_MONOTONIC`이다. CUPTI의 start/end anchor로 GPU clock을 정렬했다. GPU kernel, raw transfer service, 요청이 실제로 기다린 구간은 서로 다른 지표다. 자세한 시간 경계와 승격 조건은 [measurement contract](../sd_pdv_phase6/EVALUATION.md)에 있다.

### 통신을 세는 경계

**초기 KV handoff:** Native decoder가 외부 KV를 요청한 시점부터 scheduler가 수신 완료를 처리한 시점까지다. NIXL backend의 READ service time과 별도로 보고한다. 이 boundary에는 수신 완료 처리도 들어간다. 이 harness는 Prefill 응답의 내부 token을 사용자에게 보내지 않는다. 첫 사용자 token은 generation SSE에서 측정했다.

**반복 D/V 호스트 메시지:** Target send 진입부터 actor enqueue까지, actor reply 준비부터 Target receive까지의 합이다. Draft 초기화는 제외했다. Draft actor queue, feature staging, GPU 실행, Target packing과 GPU 대기는 별도다. 순수 NVLink 시간으로 해석하지 않는다.

**요청과 round 분해:** 서로 겹치는 구간은 중복해서 합산하지 않는다. 구분할 수 없는 시간은 residual에 남긴다. TTFT와 E2E 합은 독립 client receipt와 대조한다. 낮은 closure error는 합계 검증이다. residual이 작거나 전체 원인이 확인됐다는 뜻은 아니다.

## 초기 재현과 반대 증거

기존 Phase V 조건을 그대로 재현했다. 3GPU DFlash K15, Natural EOS LongBench, QPS 6.4, N1,280이다. Native 2P/1DV는 1,280/1,280건이 SLO를 통과했다. Graph 2PV/1D는 632/1,280건이 통과했다. SLO-goodput은 각각 6.193, 3.034 req/s였다. 해당 성능 비교만으로 차이의 원인을 통신이라고 단정하지 않는다.

| 배치 | SLO 충족 | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | Positive burst gap p99 (ms) | Committed tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash Native 2P/1DV | 1,280/1,280 | 6.193 | 969.545 | 9.839 | 3,610.901 | 114.356 | 1,421.306 |
| DFlash Agg DP3 | 1,228/1,280 | 5.944 | 524.430 | 11.696 | 3,059.709 | 187.080 | 1,415.176 |
| DFlash Graph 2PV/1D | 632/1,280 | 3.034 | 983.727 | 31.983 | 7,879.636 | 253.882 | 1,407.460 |
| Target AR Agg DP3 | 1,250/1,280 | 5.979 | 519.667 | 20.182 | 7,719.409 | 181.832 | 1,402.594 |

모든 arm의 실제 arrival window는 205.665 s였다. 동일한 1,280개 요청과 도착 순서를 사용했다. 고유 prompt는 159개였다. Native P/DV와 PV/D의 committed throughput 차이는 0.97%였다. SLO-goodput 차이는 51.0%였다. DFlash Agg는 Native P/DV보다 TTFT와 E2E가 낮았다. Native P/DV는 TPOT와 burst gap이 낮았다. 두 Native 배치의 SLO-goodput 차이는 약 4.2%였으므로 이 한 번의 재현에서는 Near tie다.

같은 요청 로그에서 burst-gap 한도만 150 ms에서 250 ms로 변경했다. PV/D는 632/1,280건에서 1,206/1,280건으로 늘어 90% 기준을 통과했다. Goodput은 3.034에서 5.789 req/s로 높았다. Native P/DV는 1,280/1,280건, 6.193 req/s로 그대로였다. 반대로 TTFT 한도만 0.5 s로 줄이면 AR Agg만 90%를 넘었다(1,165/1,280). 이 결과는 **Offline SLO oracle**이다. 다른 SLO에서 새로 실행한 결과가 아니다.

같은 지속 대조의 GPU별 sampled peak VRAM은 Native 2P/1DV에서 45.86, 45.89, 45.53 GiB였다. Graph 2PV/1D는 Target 두 대에서 43.90, 44.09 GiB, Draft에서 18.72 GiB였다. PV/D는 이 대조에서 Target 전체 replica 하나와 초기 KV handoff를 피했다. GPU별 peak는 같은 순간의 전역 peak가 아니다. KV 예산은 Engine 기준 설정이며, Architecture별 총 KV 용량을 같게 제한한 비교가 아니다.

Runtime은 Graph PV/D의 Target당 모델 로딩 메모리 15.27 GiB와 KV 174,752 token을 보고했다. Native 2P/1DV는 Worker당 17.30 GiB와 KV 153,440 token이었다. Native 모델 로딩 값에는 Draft도 포함된다. Graph Draft checkpoint 파일은 1.95 GiB다. 이는 Draft GPU의 resident allocation이 아니다.

2GPU, 16K/128, QPS 1.5에서는 초기 KV handoff가 반복 호스트 메시지보다 컸다. DFlash K15의 요청별 중앙값은 208.768 ms와 34.615 ms였다. EAGLE3 K5는 209.164 ms와 35.038 ms였다. 각각 48개 동일 출력 요청을 짝지었다. 관측한 비용 범위에서 장문 초기 handoff는 무시할 수 없다.

## 초기 KV 대 반복 D/V 메시지

2GPU DFlash K15, QPS 1.8의 고정 1K 입력에서 길이를 바꿨다. 각 행은 동일 prompt, 도착 순서와 출력 토큰열이 확인된 64건이다. 아래 비율은 개별 요청을 먼저 짝지은 뒤 요약했다. 표의 두 중앙값을 나눈 값이 아니다.

| 실제 출력 길이 | KV handoff p50 (ms) | 반복 메시지 p50 (ms) | 요청별 비율 p50 [95% CI] | 반복 메시지가 큰 요청 | Generation 비중 p50 | 계측 판정 |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 15.242 | 2.501 | 0.167 [0.149, 0.198] | 0/64 | 1.41% | Diagnostic |
| 64 | 72.526 | 9.949 | 0.158 [0.137, 0.174] | 0/64 | 1.45% | Qualified host accounting |
| 256 | 66.132 | 27.094 | 0.414 [0.379, 0.474] | 1/64 | 1.54% | Qualified host accounting |
| 512 | 58.195 | 42.635 | 0.724 [0.662, 0.838] | 16/64 | 1.93% | Diagnostic |
| 1,024 | 51.682 | 62.666 | 1.349 [1.146, 1.568] | 50/64 | 1.76% | Qualified host accounting |

1K/1,024에서 두 비용이 역전됐다. 그러나 반복 메시지의 Generation 비중은 중앙값 1.76%, E2E 비중은 1.72%였다. 이 비용만으로 PV/D의 스트리밍 손실을 설명할 수 없다. 16-token 행은 PV/D TTFT observer 차이가 5.20%였다. 512-token 행은 PV/D clean-to-clean TPOT 차이가 7.23%였다. 두 행을 적격 수치로 승격하지 않았다. CI는 동일 prompt를 묶어 재표집했다. 독립 서버 시작의 변동을 뜻하지 않는다.

별도 prompt 집합 96건에서 QPS 1.8을 유지했다. 64-token과 512-token 조건은 적격이었다. 반복 메시지/KV 비율의 중앙값은 각각 0.163 [0.138, 0.211], 0.685 [0.636, 0.759]였다. 1,024-token에서는 비율 1.167 [1.076, 1.320]과 67/96건의 역전을 관측했다. 그러나 PV/D TTFT observer 차이가 5.03%였다. 이 독립 반복의 장문 출력 셀은 **Diagnostic**이다.

같은 96개 prompt의 또 다른 서버 시작에서는 1,024-token 비율이 1.160 [1.047, 1.330]이었다. 61/96건에서 반복 메시지가 더 컸다. PV/D TPOT observer 차이가 8.91%여서 이 관측도 Diagnostic이다. 관측 방향이 여러 번 같았지만, 이 두 시작을 독립 적격 재현으로 세지 않는다.

QPS를 1.25로 내린 별도 시작은 96건의 출력 일치와 계측 관문을 통과했다. KV p50은 58.674 ms, 반복 메시지 p50은 65.069 ms였다. 요청별 비율은 1.068 [0.962, 1.256]이고 51/96건에서 반복 메시지가 더 컸다. Generation 비중 중앙값은 1.84%였다. 신뢰구간이 1을 포함한다. QPS 1.8의 강한 역전을 낮은 부하에서도 같은 강도로 재현했다고 보지 않는다.

같은 1K/64, QPS 1.8의 DFlash K7과 K15도 각각 64건의 적격 짝 비교를 얻었다. PV/D 반복 호출 p50은 25회와 24회였다. 반복 메시지 p50은 9.853 ms와 9.949 ms였다. Draft token 수락률의 요청별 중앙값은 23.81%와 11.59%였다. 이 조건에서는 수락률이 달라도 호출 수와 누적 메시지 시간이 비슷했다.

출력을 64 token으로 고정하면 반대 조건이 나타났다. DFlash K15의 적격 1K, 4K 및 16K에서 초기 KV handoff 중앙값은 각각 72.526, 75.706, 191.666 ms였다. 반복 메시지는 9.949, 10.659, 18.201 ms였다. 8K의 초기 KV 98.494 ms와 반복 메시지 13.144 ms는 PV/D TPOT clean-to-clean 변동 17.44% 때문에 Diagnostic이다. 이 비교는 요청별 KV demand와 부하 조건을 함께 반영한다. 입력 token 수만으로 exposed KV 대기를 예측하지 않는다.

별도 32K/64 bank의 DFlash K15, QPS 0.65, N30도 관문을 통과했다. 초기 KV handoff p50은 355.115 ms였다. Raw READ p50은 325.797 ms였다. 반복 메시지 p50은 20.538 ms였다. 요청별 비율은 0.057 [0.049, 0.065]이었다. Native가 기록한 초기 KV는 요청당 5,502,926,848 byte였다. PV/D가 피하지 못한 초기 Draft feature는 중앙값 1,342,177,280 byte였다. 두 값은 각각 KV receipt와 feature payload다. 같은 물리 복사의 시간이나 양을 뜻하지 않는다.

이 32K 대조에서는 Target KV handoff를 피한 PV/D가 오히려 늦었다. Native P/DV는 29/30건, PV/D는 0/30건이 SLO를 통과했다. 계측 cohort의 TTFT p95는 각각 3,037.303 ms, 7,818.680 ms였다. 이 결과로 초기 KV를 피한다는 장점 하나가 전체 latency 개선을 보장하지 않음을 확인했다. 32K bank와 부하는 앞의 1K–16K sweep과 다르다.

같은 1K/64에서 Target의 blocking `.cpu()` 호출 구간은 PV/D E2E의 약 59%였다. 이 호출은 원래 경로에 있었다. 계측을 위해 새로운 device-wide synchronization을 삽입하지 않았다. 이 시간은 앞선 Target GPU 작업과 control copy를 모두 기다릴 수 있다. Raw copy latency나 추가 비용으로 그대로 합산하지 않는다.

DFlash K15, 2GPU 1K/512의 별도 DMA **Diagnostic**에서는 23건의 전체 lifecycle이 capture 안에 있었다. 요청별 blocking `.cpu()` 구간의 93.7%가 중앙값 기준으로 요청이 포함된 Target kernel과 겹쳤다. 이 중복은 복사 시간 대비 사전 GPU 작업의 대기를 구분하는 단서다. 이 캡처의 clean-to-clean TPOT 차이는 16.69%였다. 따라서 93.7%를 적격 성능 원인 비율로 사용하지 않는다. Feature peer-copy endpoint는 CUPTI에서 확인되지 않았다. 전송이 없었다는 뜻은 아니다.

Driver callback만 쓴 짧은 재시도에서도 control copy는 기록됐지만 feature peer-copy endpoint는 분리되지 않았다. TPOT clean-to-clean 차이는 19.18%였다. 이 재시도 역시 Diagnostic이다. 순수 feature 전송 시간과 전체 critical-path 기여율은 보류했다.

### 지연 민감도 대조

DFlash K15 2GPU PV/D, 1K/512, QPS 2.5에서 기존 send 직전에 지연을 추가했다. 각 조건에서 clean/profile/clean의 64개 출력이 일치했다.

| 설정 | 요청당 실제 추가 대기 중앙값 | E2E 차이 중앙값 [95% paired CI] |
|---:|---:|---:|
| 0 µs | 0.000 ms | −49.069 [−120.959, 16.341] ms |
| 250 µs | 38.126 ms | 54.152 [40.809, 80.126] ms |
| 500 µs | 67.265 ms | 420.047 [251.697, 639.670] ms |

이 실험은 **Causal sensitivity diagnostic**이다. 500 µs arm의 clean-to-clean 요청별 E2E 차이는 중앙값 178.054 ms였다. 더 큰 E2E 차이를 모두 주입한 지연에 귀속하지 않는다. 250 µs 조건은 반복적인 대기가 사용자 latency에 노출될 수 있다는 근거다. 평상시의 전송 비용이나 차이의 원인 비율은 아니다.

### 동일 PV/D의 control 경로 대조

DFlash K15, 2GPU PV/D, 1K/512, QPS 2.5의 64건에서 기존 mapped-host packed transport와 기존 GPU-resident peer transport를 비교했다. 양쪽 Clean/Profile/Clean과 출력 일치 관문을 통과했다. Mapped-host의 Target blocking `.cpu()` 경계 p50은 2,199.852 ms였다. Peer의 sender-event 대기 p50은 2,168.471 ms였다. 순수 호스트 메시지 경계 p50은 50.820 ms와 47.023 ms였다.

Peer의 paired E2E 차이는 −15.794 ms [−31.310, −5.968]였다. 관측한 두 arm의 E2E 중앙값은 약 3.3 s였다. Control transport를 바꿔도 2 s를 넘는 반복 dependency wait는 남았다. 복사 대신 기다린 이벤트도 앞선 GPU 작업의 완료를 포함한다. 따라서 이 작은 개선을 pure NVLink 효과로 해석하지 않는다. 같은 대조의 Natural EOS, QPS 2.8은 Peer TTFT observer 차이 5.015%로 Diagnostic이다.

## 지속 부하의 스트리밍 tail

계측하지 않은 3GPU 재현에서 Graph PV/D의 1,280건은 모두 완료됐다. 646건이 burst-gap SLO를 위반했다. 57건은 TPOT SLO를 위반했다. 두 실패 집합은 겹친다. TTFT와 E2E deadline은 모두 충족했다. PV/D의 SLO 충족 건수는 도착 순서 사분위별로 127, 194, 144, 167/320이었다. 따라서 마지막 구간에서만 비롯된 손실은 아니다.

같은 지속 trace의 별도 host 계측은 Native와 PV/D 모두에서 1,280/1,280건의 Engine/client 이벤트를 연결했다. 그러나 Native TPOT observer 차이는 6.55%, clean drift는 8.66%였다. 출력 토큰열은 계측 전후와 Clean끼리도 달랐다. 두 배치 간 완전 일치한 출력은 700/1,280건이었다. 전체 원인 분해는 **Diagnostic**이다.

계측한 Native에서 통과하고 PV/D에서 위반한 651건의 요청마다 가장 큰 positive burst gap을 택했다. 이 interval 길이의 합에서 Target blocking `.cpu()` 경계가 87.37%였다. 같은 출력까지 만족하는 사후 부분집합 312건에서는 87.67%였다. 순수 호스트 양방향 메시지 구간은 651건 합계의 0.28%였다. 가장 크게 관측된 구간은 Target의 기존 동기 대기다. 이 비율을 실패 원인의 인과적 기여율로 해석하지 않는다. 별도 물리 진단의 raw DMA와 이 요청별 대기는 서로 다른 범위다.

같은 Diagnostic PV/D에서 E2E 40–60백분위의 256건은 E2E 구간 합의 59.10%가 이 Target blocking 경계였다. TPOT가 p95 이상인 64건에서는 66.87%, 요청별 burst gap p95가 상위 5%인 64건에서는 72.24%였다. PV/D SLO 통과 624건은 52.24%, 위반 656건은 67.00%였다. 이 그룹들은 겹친다. 관측한 대기 위치와 tail의 관계를 보여준다. 순수 전송이 tail을 만든 비율은 아니다.

EAGLE3 K5, 2GPU의 별도 Natural EOS LongBench holdout(N96, QPS 2.0)에서 **적격 host accounting**을 확보했다. Batch-invariant Greedy와 전체 출력 일치를 확인했다. 계측한 Native P/DV는 96/96건, PV/D는 24/96건이 SLO를 충족했다. TTFT p95는 919.714 ms와 819.718 ms였다. TPOT p95는 17.043 ms/token과 43.569 ms/token이었다. 이 대조에서는 PV/D의 TTFT가 더 낮았지만 streaming 지연이 더 컸다. 일반 serving 설정의 독립 반복과 합치지 않는다.

같은 EAGLE3 요청에서 KV handoff p50은 84.701 ms, NIXL READ p50은 48.668 ms, 반복 메시지 p50은 58.515 ms였다. 요청별 비율은 0.676 [0.420, 0.847]이었다. 반복 메시지의 Generation 비중 p50은 0.92%였다. Native만 SLO를 충족한 72건의 최대 burst gap을 합산하면 Target blocking 경계는 88.26%, 엄격한 양방향 메시지는 0.23%였다. 따라서 Target 대기가 집중된 위치는 DFlash 진단에서만 관측된 현상이 아니다. 이 적격 EAGLE3 대조도 해당 구간의 순수 GPU 복사와 선행 연산을 분리하지는 않는다.

3GPU DFlash Natural EOS를 Batch-invariant Greedy의 N128로 다시 계측했다. QPS 3.2와 6.4 모두 출력이 128/128건 일치했다. 각각 Native는 128/128건, PV/D는 104/128건과 37/128건이 SLO를 충족했다. Native만 통과한 요청의 최대 gap을 합산하면 Target blocking 경계가 92.08%와 92.28%였다. 그러나 QPS 3.2는 Native E2E clean-to-clean 차이 5.31%, QPS 6.4는 PV/D TPOT clean-to-clean 차이 12.25%로 짝 비교 관문을 넘지 못했다. 두 결과를 **Diagnostic**으로 남겼다.

### 4GPU held-out 지속 대조

DFlash K15, Natural EOS LongBench, QPS 9.5, N1,792다. 동일 arrival trace의 도착 구간은 186.134 s였다. 고유 prompt는 160개였다. 4개 SD 배치가 모두 1,792건을 완료했다. 별도 Batch-invariant Greedy 대조에서 네 배치가 각각 32/32건 일치했다. TP2×DP2는 같은 TP의 AR을 사용했다.

| 배치 | SLO 충족 | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | Positive burst gap p99 (ms) | Committed tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash Agg DP4 | 1,545/1,792 | 8.236 | 561.237 | 18.225 | 4,280.517 | 198.893 | 2,210.370 |
| DFlash Agg TP2×DP2 | 1,690/1,792 | 9.033 | 538.403 | 25.109 | 4,486.885 | 153.384 | 2,224.886 |
| DFlash Native 2P/2DV | 1,792/1,792 | 9.530 | 2,358.498 | 9.802 | 4,350.379 | 112.253 | 2,204.118 |
| DFlash Graph 3PV/1D | 583/1,792 | 3.094 | 1,298.746 | 50.084 | 11,420.530 | 266.003 | 2,224.251 |
| AR Agg DP4 | 1,641/1,792 | 8.633 | 547.191 | 30.244 | 9,668.190 | 191.857 | 2,203.914 |
| AR Agg TP2×DP2 | 1,714/1,792 | 9.077 | 580.253 | 31.241 | 9,304.056 | 136.411 | 2,201.710 |

Native 2P/2DV와 PV/D의 committed throughput은 1% 안에서 같았다. 그러나 PV/D의 SLO-goodput은 Native보다 67.5% 낮았다. Native 2P/2DV는 가장 빠른 TPOT, TP2×DP2는 가장 빠른 TTFT, Agg DP4는 가장 빠른 E2E를 보였다. Agg DP4는 90% 기준에 못 미쳤다. TP2×DP2는 DP4보다 TPOT가 높았지만 burst gap이 더 낮았고 90%를 넘었다. Token throughput만으로 streaming latency를 설명하지 못한다. 이 순위는 동일 GPU 예산에서 비교한 실제 배포 설정의 순위다. 3GPU와 4GPU의 offered QPS 및 bank는 달라서 이 두 지속 대조를 GPU scaling 비교로 쓰지 않는다.

같은 trace에서 AR TP2×DP2의 Goodput도 90%를 넘었다. Native DFlash 2P/2DV와의 Goodput 차이는 4.99%였다. AR은 TTFT가 더 낮았고 DFlash는 TPOT와 E2E가 더 낮았다. AR 기준선을 제외하면 해석이 달라질 수 있다.

Native P TP2 / DV TP2도 같은 4GPU trace에서 시험했다. DFlash K15는 1,792건을 모두 완료했지만 359건만 SLO를 통과했다. Goodput은 1.779 req/s였다. TTFT/TPOT p95는 17,170.915 ms/11.089 ms/token이었다. 동일 예산의 2P/2DV는 독립 TP1 worker를 각 단계에 두 개 둔다. 단계별 TP2와 독립 Worker replication을 같은 구성으로 해석하지 않는다.

같은 단계별 TP2 설정에서 AR도 1,792건을 모두 완료했다. 463/1,792건이 SLO를 통과했고 Goodput은 2.231 req/s였다. TTFT/TPOT p95는 20,353.226 ms/22.745 ms/token이었다. E2E p95는 25,310.506 ms였다. 단계별 TP2의 DFlash와 AR 모두 이 trace에서 90% 기준에 못 미쳤다.

4GPU의 동일 요청에 TTFT 한도만 2 s를 적용하면 Native 2P/2DV는 1,596/1,792건(89.06%)으로 90% 기준 아래로 내려간다. Agg TP2×DP2는 1,690/1,792건(94.31%)을 유지한다. 반대로 burst-gap 한도만 100 ms로 줄이면 Native는 1,792/1,792건을 유지하고 Agg TP2×DP2는 1,098/1,792건이다. 이는 동일 요청으로 계산한 **Offline SLO oracle**이다. 변경한 SLO에서 새롭게 처리량을 측정하지 않았다.

### 5GPU held-out 지속 대조

DFlash K15, Natural EOS LongBench, QPS 10.5, N2,048이다. 고유 prompt는 160개, 도착 구간은 194.981 s였다. 네 배치 모두 별도 Batch-invariant Greedy에서 32/32건을 통과했다.

| 배치 | 정상 완료 | SLO 충족 | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | Positive burst gap p99 (ms) | Committed tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agg DP5 | 2,048/2,048 | 1,909/2,048 | 9.700 | 539.368 | 14.721 | 3,634.889 | 191.560 | 2,417.886 |
| Native 2P/3DV | 2,047/2,048 | 2,016/2,048 | 10.244 | 3,926.662 | 7.987 | 5,247.347 | 80.962 | 2,427.229 |
| Native 3P/2DV | 2,048/2,048 | 2,047/2,048 | 10.406 | 1,088.129 | 11.469 | 3,922.922 | 114.476 | 2,404.648 |
| Graph 4PV/1D | 2,048/2,048 | 1,214/2,048 | 6.158 | 852.744 | 33.001 | 7,703.858 | 250.979 | 2,422.819 |

Native 2P/3DV에서 요청 1건이 Prefill HTTP 연결 종료로 실패했다. 실패를 분모에 남겼다. 원인을 GPU 실행 오류로 확정하지 못했다. 이 시작은 완료 관문을 통과한 공식 region 순위와 구분했다.

같은 trace의 Native 2P/3DV 독립 재시작은 2,048/2,048건을 완료했다. 2,037/2,048건이 SLO를 충족했고 Goodput은 10.347 req/s였다. TTFT/TPOT p95는 3,773.242 ms/8.107 ms/token이었다. 재시작과 Native 3P/2DV의 Goodput 차이는 0.57%였다. 두 비율은 Near tie다. 2P/3DV의 TPOT가, 3P/2DV의 TTFT가 더 낮았다. 다른 배치까지 독립 재시작한 비교로 해석하지 않는다.

Native 3P/2DV의 SLO-goodput은 Agg DP5보다 7.27% 높았다. Agg DP5의 TTFT와 E2E는 더 낮았다. Graph PV/D의 committed throughput은 Native 3P/2DV보다 0.76% 높았지만 SLO-goodput은 40.8% 낮았다. 따라서 Draft 전용 GPU를 여러 Target이 공유하더라도 검증한 지속 부하의 streaming 손실이 사라지지 않았다. 같은 5GPU의 N64 선별에서는 Graph가 61/64건을 충족했다. 그 짧은 cohort의 90% 통과는 지속 용량을 보장하지 않았다.

### 측정한 통신 경계와 지연 차이

1K/1,024에서 NIXL READ backend service p50은 18.760 ms였다. Exposed KV dependency p50은 51.682 ms였다. 측정한 KV 의존성은 첫 사용자 token 이전에 끝났다. PV/D에서 V→D control 메시지와 D→V reply 메시지의 p50은 각각 25.880 ms와 38.117 ms였다. 둘을 합한 요청별 중앙값은 62.666 ms였다. 같은 요청의 반복 메시지에서 초기 KV를 뺀 값은 중앙값 16.086 ms, 95% CI [6.874, 26.506] ms였다. 같은 요청의 전체 PV/D E2E 증가 중앙값은 1,452.797 ms였다. 서로 다른 중앙값의 비율을 인과적 기여율로 표시하지 않는다.

같은 64건을 합산하면 두 관측 통신 경계의 차이는 2,293.058 ms였다. E2E 차이 합계는 110,574.312 ms였다. 이 기술적 회계 비율은 2.07%다. 통신 제거 시 얻을 수 있는 속도 향상이 아니다. 1K에서 KV backend가 보고한 전송량은 요청당 171,966,464 byte였다. PV/D가 기록한 반복 V→D feature와 D→V proposal payload의 중앙값은 각각 92,405,760 byte와 16,920 byte였다. 이 payload는 tensor와 packet 경계의 크기다. NVLink 전체 트래픽과 같지 않다.

같은 대조의 TTFT 평균은 Native P/DV 164.740 ms, PV/D 106.400 ms였다. E2E 평균은 3,205.896 ms와 4,933.620 ms였다. 이 조건에서는 PV/D가 TTFT만 개선했다. Proposed token이 있는 Engine commit 간 구간은 P/DV에서 12,014개, PV/D에서 12,043개였다. 구간 평균과 p95는 각각 16.206/19.921 ms, 25.660/30.621 ms였다. PV/D 구간당 평균은 V→D 메시지 0.181 ms, D→V 메시지 0.278 ms, actor queue 0.104 ms였다. Target blocking 경계는 16.617 ms였다. CPU에서 이 경계에 머무른 시간은 GPU 복사 시간과 같지 않다.

두 배치 모두 64건의 TTFT/E2E 상대 closure error p95가 0.000001% 미만이었다. 그러나 E2E 미분류 시간 비중의 p95는 Native P/DV 57.45%, PV/D 0.95%였다. PV/D의 낮은 residual에는 넓은 Target blocking 구간이 관측된 영향이 있다. 서로 다른 경계의 세밀도를 숨기지 않는다. Host submit duration을 GPU service time으로 바꾸거나 미분류 대기를 특정 단계의 병목으로 단정하지 않는다.

같은 1K/1,024, QPS 1.8 trace에 Agg와 PD/V도 추가했다. 네 배치 모두 Batch-invariant Target AR의 전체 출력과 64/64건이 일치했다. 아래 값은 계측 cohort의 p95다. 일반 serving 순위에 섞지 않는다.

| 배치 | TTFT (ms) | TPOT (ms/token) | E2E (ms) | 관측 범위 |
|---|---:|---:|---:|---|
| Agg | 102.715 | 10.447 | 10,781.716 | Qualified host accounting |
| P/DV | 190.077 | 7.972 | 8,313.270 | Qualified host accounting |
| PV/D | 128.784 | 12.853 | 13,237.886 | Qualified host accounting |
| PD/V | 186.563 | 8.184 | 8,530.539 | Diagnostic |

PD/V에서 TTFT clean-to-clean 차이는 5.17%였다. 전체 출력은 맞았지만 이 조건의 host latency 분해는 관문을 통과하지 않았다. 또한 PD/V 계측은 placed Draft 실행과 copy submission을 묶어 기록한다. 두 방향의 순수 exposed 통신을 분리한 값으로 쓰지 않았다.

EAGLE3 K5의 적격 1K/64에서는 반복 메시지와 KV handoff의 요청별 비율 p50이 0.190이었다. 16K/64에서는 0.085였다. 1K/512 및 1K/1,024에서 반대 방향이 관측됐지만, 각각 observer TTFT 차이 6.84%와 clean-to-clean TTFT 차이 63.31%로 관문에 실패했다. 이 두 관측은 Diagnostic이다.

다른 prompt 96건과 QPS 1.0에서 EAGLE3 K5 1K/512의 역전을 적격으로 확인했다. 모든 출력이 배치 간 일치했다. KV p50은 73.219 ms, raw NIXL READ p50은 23.488 ms, 반복 메시지 p50은 90.659 ms였다. 요청별 비율은 중앙값 1.248 [1.207, 1.311]이며, 86/96건에서 반복 메시지가 더 컸다. Generation과 E2E 비중 중앙값은 각각 1.26%, 1.24%였다. 같은 낮은 부하에서 1K/1,024 비율은 2.086이었지만 PV/D E2E clean-to-clean 차이 8.58%로 Diagnostic이다. 1K/64도 PV/D TPOT drift 26.26% 때문에 Diagnostic이다.

| 적격 역전 조건 | PV/D 반복 호출 p50 | 양방향 메시지 p50 (ms/call) | 메시지 p50 (ms/committed token) | 초기 Draft feature p50 (byte) | 반복 feature / proposal p50 (byte) |
|---|---:|---:|---:|---:|---:|
| DFlash K15, 1K/1,024, QPS 1.8 | 141 | 0.463 | 0.061 | 41,943,040 | 92,405,760 / 16,920 |
| EAGLE3 K5, 1K/512, QPS 1.0 | 183.5 | 0.509 | 0.177 | 25,165,824 | 27,058,176 / 7,340 |

한 호출은 관측된 V→D control과 D→V reply 한 쌍이다. 이 표는 각각 요청 단위로 정규화한 뒤 중앙값을 구했다. 초기 Draft feature는 반복 합계에 포함하지 않았다. EAGLE3의 방향별 메시지 p50은 V→D 39.335 ms, D→V 52.157 ms였다. EAGLE3의 Native KV payload p50은 155,189,248 byte였다. 두 모델 행은 K, 출력 길이와 QPS도 다르다. 알고리즘 자체의 비용을 분리하는 대조는 아니다.

## 독립 서버 시작: 2GPU holdout

DFlash K15, Natural EOS LongBench, QPS 3.6에서 128개의 고유 prompt를 사용했다. 배치마다 서버를 세 번 독립적으로 시작했다. 모든 시작의 prompt와 도착 trace는 같았다. 도착 구간은 시작당 34.551 s였다. 각 p95와 Goodput은 시작별 요약의 중앙값이다. 세 시작의 요청을 합쳐 p95를 다시 계산하지 않았다. 이 대조는 180 s 지속 부하와 별도다.

| 배치 | SLO 충족 (각 N128) | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | Positive burst gap p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Agg DP2 | 119, 120, 120 | 3.348 | 652.846 | 12.324 | 3,423.703 | 192.054 |
| Agg TP2 | 124, 124, 124 | 3.522 | 581.447 | 15.320 | 2,860.873 | 137.103 |
| Native P/DV | 128, 128, 128 | 3.573 | 1,488.115 | 6.718 | 3,055.870 | 74.385 |
| Graph PV/D | 26, 28, 26 | 0.706 | 3,123.147 | 55.826 | 15,646.696 | 274.855 |

모든 요청을 완료했다. Native P/DV와 Agg TP2의 Goodput 차이는 1.46%였다. 이 차이를 명확한 종합 우위로 해석하지 않는다. P/DV의 TPOT가 가장 낮았다. Agg TP2의 TTFT와 E2E가 가장 낮았다. PV/D의 SLO 손실은 세 시작 모두에서 관측됐다.

별도 Natural EOS Math/Chat, 2GPU, QPS 3.6, N128에서는 네 배치 모두 128/128건을 충족했다. 이 한 번의 시작에서 Graph PV/D의 Goodput은 3.585 req/s, Agg TP2는 3.662 req/s였다. PV/D TTFT/TPOT p95는 117.375 ms/7.150 ms/token, Agg TP2는 54.971 ms/2.745 ms/token이었다. PV/D가 모든 자연 종료 부하에서 SLO를 위반하지는 않았다. 이 조건에서 가장 강한 Native보다 좋은 latency를 확인한 것은 아니다.

## 물리 계측과 interference 대조

3GPU 2PV/1D, 1K/512, QPS 3.2의 Batch-invariant Greedy 대조에서 DFlash와 EAGLE3는 각각 적격 CUPTI 캡처를 얻었다. 이 대조는 Natural EOS QPS 6.4의 지속 성능 대조와 다르다.

| SD | Target별 kernel-active | Draft kernel-active | Target-any 활성 중 Draft kernel-idle | 관측된 actor queue가 있는 동시 구간 | 서로 다른 요청의 순수 D/V overlap |
|---|---:|---:|---:|---:|---:|
| DFlash K15 | 61.7%, 60.9% | 20.1% | 82.7% | 0.223 s | 1.393 / 11.969 s |
| EAGLE3 K5 | 57.0%, 57.0% | 29.8% | 71.2% | 0.158 s | 2.515 / 11.972 s |

`Target-any`는 Target GPU 중 하나 이상에서 kernel이 실행 중인 시간의 합집합이다. 하나의 GPU가 계속 80% 이상 사용됐다는 뜻은 아니다. Draft kernel-idle은 copy나 GPU memory activity까지 없다는 뜻이 아니다. Actor queue에서 확인되지 않은 작업은 Target 측 readiness와 구분했다.

| 전체 capture 기준 | Target만 활성 | Draft만 활성 | 둘 다 활성 | 둘 다 kernel-idle | Target만 활성, actor enqueue 관측 |
|---|---:|---:|---:|---:|---:|
| DFlash K15 | 70.83% | 5.29% | 14.82% | 9.06% | 1.86% |
| EAGLE3 K5 | 63.24% | 4.21% | 25.63% | 6.92% | 1.32% |

마지막 열은 첫 열의 부분집합이다. 입력 staging이 관측된 교집합은 DFlash 0.955 s, EAGLE3 0.414 s였다. 이는 actor가 이미 작업을 준비 중인 시간이다. Queue가 비어 보인 구간 전체를 dependency idle이나 놀고 있는 GPU로 분류하지 않았다.

별도 일반 지속 실행에서 warm-up을 제외한 Draft actor batch도 집계했다. 3GPU 2PV/1D는 11,366개 중 52개(0.46%), 4GPU 3PV/1D는 11,556개 중 426개(3.69%), 5GPU 4PV/1D는 22,366개 중 1,966개(8.79%)가 다른 Target의 요청을 합쳤다. Draft row 기준 비중은 각각 1.20%, 7.29%, 15.34%였다. Actor queue 대기 p95는 3.496, 5.069, 4.354 ms였다. 부하와 요청 집합이 같은 GPU scaling 대조가 아니다. 이 차이를 Target 한 대 추가의 인과 효과로 해석하지 않는다.

다음 DFlash K15, 1K/512의 capture는 모두 물리 관문을 통과했다. 4·5·6GPU의 160개 prompt, 도착 trace와 QPS 5.0은 같다. Prompt/arrival 해시로 일치를 확인했다. 8GPU는 QPS 9.5의 별도 확장 부하다.

| 배치 | Capture (s) | Target별 kernel-active | Draft kernel-active | Target-any 활성 중 Draft kernel-idle | 그중 actor enqueue 관측 (s) | 다른 요청의 순수 D/V overlap (s) |
|---|---:|---:|---:|---:|---:|---:|
| 4GPU 3PV/1D | 13.979 | 58.18–64.72% | 29.41% | 70.91% | 0.767 | 3.306 |
| 5GPU 4PV/1D | 13.971 | 66.49–67.19% | 42.39% | 57.64% | 0.708 | 5.531 |
| 6GPU 5PV/1D | 13.974 | 67.19–68.78% | 50.19% | 49.77% | 0.739 | 6.700 |
| 8GPU 7PV/1D | 9.970 | 63.14–66.63% | 56.99% | 43.00% | 0.719 | 5.303 |

4→6GPU의 고정 부하에서 Draft 활성도는 높아졌고 조건부 idle은 줄었다. 물리 GPU 집합과 independent Target 수는 함께 바뀌었다. 8GPU는 부하도 달라 GPU 수만의 효과로 보지 않는다. 전용 Draft GPU가 항상 거의 유휴라는 설명은 맞지 않았다. 반대로 Draft 포화를 입증하지도 않았다. 6/8GPU의 일반 PV/D 지속 성능은 이 계측으로 추정하지 않는다.

6GPU 5PV/1D의 첫 QPS 8.0 capture에서 Draft kernel-active는 47.24%였다. TPOT observer 차이가 6.84%였다. 이 값은 **Diagnostic**이며, 적격 고정 부하 표에 포함하지 않았다.

같은 GPU에서 독립적인 고정 작업을 공존시켰다. 표는 standalone p95 대비 공존 p95다. 각 역할과 phase는 32회 이상이다. Standalone 전후 차이 5% 이하와 exact replay를 확인했다.

| SD | P+D: P / D | D+V: D / V | P+V: P / V |
|---|---:|---:|---:|
| DFlash K15 | 1.791× / 1.631× | 1.664× / 1.868× | 2.030× / 2.104× |
| EAGLE3 K5 | 1.687× / 1.873× | 1.845× / 1.610× | 2.022× / 2.123× |

이 결과는 **Offline replay**다. 별도 forward의 공존을 측정했다. Native mixed batch의 효율이나 Online Serving의 요청별 손실을 이 비율로 추정하지 않는다. PV/D에 P/V 공존이 남지만, Agg와 P/DV에도 공존 비용이 있다.

3GPU PV/D의 적격 capture에서 Target GPU마다 Prefill과 Verify가 같이 들어간 Target forward를 19개씩 관측했다. DFlash의 mix kernel union은 0.842 s와 0.831 s였다. EAGLE3는 0.859 s와 0.852 s였다. 이 수치는 두 GPU에서 직접 관측한 service time이다. 혼합 batch가 separate forward보다 더 느리다는 뜻은 아니다.

2GPU Native P/DV의 DV GPU는 적격 17.980 s window에서 kernel-active 99.3%였다. 순수 V 13.517 s, 순수 D 2.802 s를 포함했다. P GPU에도 Draft 초기화 0.182 s가 있었다. DV에서 Prefill로 표시된 45개 요청 조각은 모두 이미 1,023 token을 처리한 뒤 15개 proposal과 함께 실행됐다. 따라서 이 조각을 전체 1K 입력의 Prefill 재실행으로 보지 않는다.

2GPU 1PV/1D의 짧은 capture 재시도에서는 Target 68.44%, Draft 9.69%의 kernel-active 분율과 D/V overlap 0을 관측했다. 그러나 TPOT observer 차이는 9.47%였다. 이 재시도는 **Diagnostic**이다. 3GPU의 적격 joint activity와 같은 증거로 세지 않는다.

별도 DFlash K15 2GPU 1K/512, QPS 2.5에서 PD/V의 물리 배치를 검증했다. 13.981 s 적격 capture에서 GPU 6의 순수 P는 0.951 s, 순수 D는 2.006 s였다. GPU 7의 순수 V는 10.042 s였다. Native P/DV의 대조 capture에서는 순수 D 2.173 s와 순수 V 10.473 s가 같은 GPU 7에 있었다. 두 경로의 전체 출력은 128/128건이 일치했다. 두 경로 모두 물리 관문을 통과했다. 이 capture의 CUPTI에는 해석 가능한 peer-copy endpoint가 없었다. PD/V의 원격 경계 존재는 확인했지만, 누적 exposed 통신을 물리 GPU 복사만으로 계산하지는 않았다.

## 정합성과 취소

DFlash 2GPU의 Native P/DV, Graph PV/D와 PD/V는 계측을 켠 Batch-invariant Greedy에서 각각 Target AR과 144/144건이 일치했다. 16K/128, 1K/512, Natural EOS를 포함한다. EAGLE3 Native P/DV와 Shared PV/D는 16K/128과 Natural EOS에서 각각 96/96건이 일치했다. 이 정합성은 확률적 샘플링의 분포 보존을 증명하지 않는다.

초기 KV와 원격 메시지를 직접 비교한 DFlash K15 1K 입력의 64, 256, 512, 1,024-token 출력도 따로 검증했다. Native P/DV와 Graph PV/D는 각각 Target AR과 256/256건의 전체 출력이 일치했다. 이 출력 정합성은 observer 차이 5% 조건과 별도다.

EAGLE3와 DFlash의 2GPU P/DV, PV/D 및 PD/V에서 취소를 확인했다. 각 arm에서 스트림 1개를 9–12 token 방출 뒤 닫았다. 나머지 7건은 모두 완료했다. 취소한 prompt를 다시 제출하자 64 token을 완료했다. 이 arm의 의도된 취소를 Online Serving 실패율에 합산하지 않는다. Phase V에서 정합성이 보류된 3/4GPU PD/V는 이 결과로 승격하지 않았다.

## SD 설정과 실제 작업량

별도 Native P/DV 적격 물리 대조에서 EAGLE3 K3, K5, K7을 비교했다. 같은 Qwen3-8B, 2GPU, 1K/512, QPS 2.5 및 계획한 14 s capture를 사용했다. Capture 안에서 방출한 확정 token을 분모로 썼다. 공존, 초기 Draft 준비와 미분류 kernel은 P/D/V에 임의로 넣지 않았다.

| EAGLE3 설정 | 관측 window의 확정 token | P GPU-ms/token | D GPU-ms/token | V GPU-ms/token | 판정 |
|---|---:|---:|---:|---:|---|
| K3 | 17,823 | 0.0601 | 0.0973 | 0.6117 | Qualified physical |
| K5 | 17,909 | 0.0597 | 0.1635 | 0.5456 | Qualified physical |
| K7 | 18,074 | 0.0592 | 0.2279 | 0.4781 | Qualified physical |

K3→K7에서 token당 Draft GPU 수요는 약 134% 높아졌다. Verify 수요는 약 21.8% 줄었다. Draft의 전체 kernel-active 비중은 11.50%→27.14%였다. 이 대조는 Draft-heavy를 입증하지 않는다. 같은 N128 전체 cohort에서 Draft token 수락률은 37.11%→18.92%로 줄었다. 하지만 accepted token/round는 1.113→1.324로 늘었다. Verify round 수는 31,063→28,279였다. 이 결과는 K를 바꾸면 두 역할의 물리 수요가 반대 방향으로 움직일 수 있음을 보여준다. 배치 순위가 바뀌었다는 증거는 아니다.

DFlash K15의 같은 물리 설정도 적격이었다. D/V 수요는 확정 token당 0.1225/0.5908 GPU-ms였다. 원래 K7 capture의 TTFT observer 차이는 6.04%였다. 그 K7을 적격 K 대조에 사용하지 않는다.

이 다섯 설정 모두 별도로 실행한 같은 TP1 Target AR과 전체 출력이 각각 128/128건 일치했다. 출력 정합성과 observer 관문을 별도로 적용했다.

실패한 DFlash 대조를 10 s window로 다시 했다. 두 재시도의 prompt, 도착 trace, 부하와 warm-up 24건을 동일하게 고정했다. K7과 K15가 모두 5% 관문을 통과했다. Warm-up 설정을 바꾸면서 선택된 prompt도 앞의 14 s 대조와 달라졌다. 처음의 AR 참조는 이 차이 때문에 맞지 않았다. 같은 prompt를 쓰는 새 AR 참조에서는 각각 128/128건이 일치했다. 두 물리 대조를 합치지 않았다.

| DFlash 설정 | 관측 window의 확정 token | P GPU-ms/token | D GPU-ms/token | V GPU-ms/token |
|---|---:|---:|---:|---:|
| K7 | 12,995 | 0.0588 | 0.1170 | 0.5818 |
| K15 | 13,636 | 0.0561 | 0.1134 | 0.5443 |

DFlash K7→K15에서 Draft GPU-ms/token은 약 3.1%, Verify는 약 6.5% 낮았다. 전체 65,536개 확정 token의 Verify round는 18,930→16,570이었다. EAGLE3의 큰 Draft 수요 증가와 다른 방향이다. 모델·알고리즘별 batch와 accepted progress를 무시하고 K 하나로 물리 수요를 설명하지 않는다.

3GPU Natural EOS LongBench, QPS 8.0의 동일 64개 요청을 비교했다. DFlash 2P/1DV에서 K7→K15로 바꾸자 수락률은 26.5%→14.9%였다. 그러나 확정 token당 Verify round는 0.3531→0.3118로 줄었다. EAGLE3 2P/1DV의 K3→K7은 수락률 33.2%→15.8%, Verify round/token 0.5014→0.4752였다. 두 경우 모두 낮은 수락률을 더 많은 round와 동일시할 수 없다.

반대로 K를 고정한 DFlash K15 1K/1,024 Native P/DV에서는 실제 수락률 10% 미만인 6건에서 확정 token당 Verify round가 0.516이었다. 40% 이상인 35건에서는 0.119였다. Input/output 길이와 K가 같다. 이 비교는 사후에 관측한 수락률로 나눈 것이다. 소표본인 저수락 조건의 일반화나, 실행 전 Scheduler가 해당 수치를 안다는 가정은 하지 않는다.

같은 장문 선별에서 Native 분리 배치끼리 비교했다. AR은 1P/2D가 4.293 req/s, 2P/1D가 4.172 req/s였다. 5% 이내의 Near tie다. DFlash K15는 1P/2DV 4.757 req/s, 2P/1DV 5.110 req/s였다. 이는 2P/1DV 방향의 선별 결과다. 이 셀의 DFlash Agg는 5.344 req/s였다. 따라서 이 비교를 전체 Architecture의 승리나 독립 반복으로 확인한 worker ratio 역전이라고 부르지 않는다.

3GPU N64의 동일 shape와 QPS에 대해 EAGLE3 K3/K5/K7와 DFlash K7/K15도 비교했다. Natural EOS의 QPS 6.4와 8.0에서는 모든 SD 설정에서 두 Native 후보 중 2P/1DV가 관측 Goodput이 더 높았다. 고정 1K/512, QPS 14에서는 모든 설정에서 1P/2DV가 더 높았다. 일부 차이는 5% 이내였다. 이 matrix는 K-only 순위 역전을 보여주지 않았다.

### AR과 SD의 동일 부하 지속 대조

3GPU, Natural EOS LongBench, QPS 8.0에서 1,536개 요청과 동일 trace를 사용했다. 고유 prompt는 160개, 도착 구간은 184.844 s였다. 모든 배치가 1,536건을 완료했다. Target은 같은 Qwen3-8B다. AR과 DFlash K15의 Native Worker 비율과 Agg를 비교했다.

| 모델·배치 | SLO 충족 | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|
| AR Agg DP3 | 1,277/1,536 | 6.727 | 650.550 | 38.238 | 11,862.089 |
| AR 1P/2D | 77/1,536 | 0.279 | 81,024.581 | 12.014 | 83,706.622 |
| AR 2P/1D | 127/1,536 | 0.492 | 63,627.242 | 24.152 | 69,385.826 |
| DFlash K15 Agg DP3 | 1,163/1,536 | 6.204 | 685.192 | 26.245 | 5,125.906 |
| DFlash K15 1P/2DV | 75/1,536 | 0.269 | 86,053.955 | 7.065 | 87,044.444 |
| DFlash K15 2P/1DV | 1,509/1,536 | 7.985 | 3,390.876 | 19.721 | 7,625.745 |

90% 기준을 넘은 배치는 DFlash 2P/1DV뿐이었다. DFlash를 Agg에 적용하기만 한 조건은 AR Agg보다 SLO를 덜 충족했다. SD의 이점은 배치에 따라 달랐다. DFlash 2P/1DV의 Goodput은 이 대조에서 가장 높은 AR Goodput보다 18.7% 높았다. 그러나 TTFT는 AR Agg보다 높았고, E2E는 DFlash Agg보다 높았다. AR에서 적격 배치가 없었으므로 AR의 최적 worker ratio를 선택했다고 말하지 않는다. 이 실험은 Speculation 도입으로 적격 배치 집합이 달라진 증거다. K만 변경한 crossover의 독립 반복은 아니다.

## GPU 예산과 고정 부하 비교

DFlash K15의 동일 Natural EOS 64개 prompt와 도착 trace를 재사용했다. 설정 QPS는 6.4다. 실제 도착 구간은 12.089 s, 실현 도착률은 5.211 req/s였다. 표는 같은 GPU 예산에서 각 family의 90% 적격 후보 중 Goodput이 가장 높은 배치를 보여준다. 각 값은 한 번의 시작이다. 이 표를 지속 가능한 capacity로 해석하지 않는다.

| GPU 예산 | 관측 Agg / Native P/DV | SLO-goodput (req/s), Agg / P/DV | TTFT p95 (ms), Agg / P/DV | TPOT p95 (ms/token), Agg / P/DV |
|---:|---|---:|---:|---:|
| 2 | TP2 / 1P/1DV | 4.478 / 4.128 | 488.040 / 1,431.982 | 17.964 / 7.804 |
| 3 | DP3 / 2P/1DV | 4.502 / 4.369 | 451.280 / 874.897 | 8.313 / 8.359 |
| 4 | TP2×DP2 / 2P/2DV | 4.719 / 4.433 | 283.139 / 739.719 | 5.699 / 6.642 |
| 5 | DP5 / 3P/2DV | 4.510 / 4.479 | 456.678 / 688.720 | 5.849 / 6.278 |
| 6 | TP2×DP3 / 3P/3DV | 4.750 / 4.518 | 283.409 / 711.249 | 4.689 / 5.831 |
| 8 | TP2×DP4 / 4P/4DV | 4.744 / 4.520 | 284.036 / 729.318 | 4.056 / 5.498 |

이 고정 부하의 GPU당 Goodput은 GPU 수가 커지면 낮아졌다. 같은 부하를 더 많은 GPU에 나눈 결과다. 포화 부하에서의 상대 효율은 별개다. 3/4/5GPU의 서로 다른 QPS에서 얻은 지속 대조를 이 표의 GPU scaling 수치에 합치지 않는다.

6GPU의 별도 QPS 15 선별에서 Agg TP2×DP3는 63/64건과 9.344 req/s였다. Native 3P/3DV는 64/64건과 8.325 req/s였다. Native 2P/4DV의 TPOT p95는 6.259 ms/token으로 Agg TP2×DP3의 7.030보다 낮았다. 그러나 TTFT p95는 1,514.613 ms로 Agg의 298.282 ms보다 높았다. 같은 예산에서 두 지표를 동시에 개선하지는 못했다. 이 결과는 sustained capacity 판정이 아니다.

8GPU의 QPS 19 선별에서는 다섯 배치가 각각 64/64건을 충족했다. Agg TP2×DP4의 Goodput은 11.474 req/s, 가장 높은 Native P/DV는 4P/4DV의 9.868 req/s였다. Native 2P/6DV는 TPOT p95 5.814 ms/token으로 Agg TP2×DP4의 6.650보다 낮았다. 그러나 TTFT p95는 2,166.620 ms 대 304.488 ms였다. 설정 QPS 19의 같은 trace에서 실현 도착률은 15.471 req/s였다. 이 6·8GPU 선별에서는 강한 Agg보다 TTFT와 TPOT가 동시에 개선된 Native P/DV를 확인하지 못했다. 6·8GPU의 sustained 용량은 별도 검증하지 않았다.

6GPU와 8GPU는 각각 Agg DP, Agg TP2×DP, Native P/DV 비율 세 가지, Shared PV/D를 시험했다. 각 배치는 별도 Batch-invariant Greedy에서 같은 TP의 Target AR과 32/32건이 일치했다. 5PV/1D 및 7PV/1D는 정합성·물리 관측용이다. 두 배치의 일반 fixed/scaled serving 순위는 **Unmeasured**다.

## 기존 연구와 비교 범위

[MineDraft](https://proceedings.mlr.press/v306/tang26w.html)는 다른 request batch의 Draft와 Verify를 겹친다. [StarSD](https://arxiv.org/abs/2601.21622)는 여러 Target이 Drafter를 공유한다. [SwiftSpec](https://arxiv.org/abs/2506.11309)의 원본 평가와 이번 open-loop SLO 검증은 동일한 실행 범위가 아니다. [SPECTRE](https://arxiv.org/html/2605.08151v1)의 공유 small model은 자체 요청 처리도 맡는다. 그 구조를 이번 전용 Draft GPU와 동일시하지 않는다.

Phase V의 공식 구현과 이식 범위는 [upstream audit](../sd_pdv_phase5/UPSTREAM.md)에 남아 있다. Phase VI의 Graph Shared Drafter를 외부 논문 전체의 재현으로 표시하지 않는다. 모델별 배치는 Target weight 복제 감소, Target KV locality, 독립 scaling이라는 장점이 있다. 이 실험의 목적은 해당 장점과 반복 원격 의존성을 같은 GPU 예산에서 비교하는 것이다.

Phase V의 two-cohort 대조에서는 3GPU 2PV/1D의 실제 D/V overlap이 10.79%에서 19.88%로 증가했다. 평균 Verify batch는 8.09에서 5.44로 줄었다. TPOT p95는 25.8–28.9% 높았다. 이는 그 구현에서의 trade-off다. PV/D의 구조상 모든 pipeline에서 batch가 작아진다고 가정하지 않는다.

## 해석 범위와 다음 연구

Agg와 P/DV를 첫 Architecture 후보군으로 둘 근거가 있다. 두 배치는 반복 D/V 의존성을 같은 worker group에 둔다. P/DV는 Prefill과 generation을 분리하는 대신 초기 KV handoff를 낸다. Agg는 그 handoff가 없지만 공존 비용이 남는다. 측정한 배포에서는 두 후보가 서로 다른 latency와 SLO 요건에 맞았다. 이 결론은 모든 model-centric 배치를 제외한다는 뜻이 아니다. 특히 장문 입력·짧은 출력과 메모리 제약에서는 PV/D의 KV locality와 적은 Target replica를 보존할 가치가 있다.

PD/V는 초기 KV handoff와 반복 원격 의존성을 모두 가진다. 이는 구조적인 경계다. 더 높은 실제 지연을 뜻하지는 않는다. 2GPU DFlash의 관문을 통과한 범위에서만 관측을 사용한다. 3/4GPU PD/V의 기존 정합성 보류는 성능 열세의 증거가 아니다.

다음 단계는 작은 SD-aware 서비스 모델 검증이다. K, accepted-prefix 분포, 확정 token당 round, Prefill 길이와 batch 부하를 함께 입력으로 쓴다. 기록된 acceptance를 사용한 oracle과 사전에 예측 가능한 정보를 분리한다. 같은 GPU 예산에서 Native Agg와 P/DV의 미관측 trace를 예측한다. 실제 배치 선택의 정확도와 SLO 손실을 확인한 뒤 Scheduler 개발 여부를 결정한다.

이 실험은 stochastic exactness, 다중 호스트, APC ON의 운영 효과와 혼합 Agg+P/DV 배포를 검증하지 않았다. SM 효율이나 메모리 대역폭을 kernel-active 분율로 대체하지 않았다. 순수 feature DMA를 전체 경로에서 분리하지 못한 경우 **Unmeasured**로 남긴다. 원격 통신을 삭제한 offline 결과를 달성 가능한 speedup으로 제시하지 않는다.

### 실패 기록과 비교 제한

- 첫 4GPU 물리 capture는 관측 창이 마지막 도착 이후까지 이어져 runner가 중단했다. 이 실행에 성능·물리 수치를 배정하지 않았다. 재시도는 마지막 도착보다 먼저 끝나는 등간격 trace와 고정 capture를 사용했다.
- 일부 Phase VI observer 계획을 이전 batch entry point가 거부했다. 이 실행들은 모델 요청을 시작하지 않았다. 별도 scope 이름과 올바른 Phase VI entry point로 다시 등록했다. 최초 실행의 로그를 남겼다.
- 긴 출력의 반복 및 실제 부하 profile 중 일부는 5% observer/drift 관문에 실패했다. 적격 결과와 섞지 않았다. Native P/DV의 host residual도 원인별로 강제 배분하지 않았다.
- Phase V에서 기준 출력이 불안정했던 TP4 기반 SD는 이번 공식 순위에 넣지 않았다. TP8은 검증하지 않았다. 범위 내 합법적 TP2×DP 후보를 비교했다. 다른 TP나 더 큰 모델의 우위 여부는 미측정이다.

## 원자료와 재현

마지막 GPU 실험까지 5시간 30분이 걸렸다. Startup, warm-up, serving과 drain에 실제로 예약한 시간은 37.50 GPU-hours였다. Burner 시간은 제외했다. 60개 GPU scope에 모두 종료 receipt를 남겼다.

Runner 명령은 106개를 시도했다. 101개가 종료 코드 0으로 끝났고 5개가 실패했다. 종료 코드 0은 실험 관문 통과를 뜻하지 않는다. 배치 실행 시도는 202개였다. 요약을 남긴 요청 cohort 614개에서 87,764건을 제시했고 87,729건을 완료했다. 이 합계는 반복과 계측 대조를 포함한다. 고유 요청 수나 단일 SLO의 분모가 아니다.

원래 Checkout과 Phase V worktree의 HEAD 및 Git index 해시가 시작과 일치했다. TTS-PDV Method IV의 `a80c1bba119`, `resume_batch.json` 해시와 중단 상태를 유지했다. TTS-PDV를 재개하지 않았다. 실험을 종료한 후 GPU 0–7에서 승인된 burner의 새 token 생성을 확인했다.

전체 요청 receipt, timestamp event, CUPTI record와 실패 로그는 `/home/esjung/external/sd-pdv-phase6-20261211`에 보존한다. Git에는 model input과 서버 인증 자료를 넣지 않는다. 공개하는 artifact는 아래와 같다.

- [일반 serving과 계측 cohort CSV](../sd_pdv_phase6/artifacts/serving.csv), [SLO sensitivity](../sd_pdv_phase6/artifacts/slo_sensitivity.csv), [matched region](../sd_pdv_phase6/artifacts/region_cells.json).
- [통신 조건별 요약](../sd_pdv_phase6/artifacts/communication_summary.csv), [요청별 짝 비교](../sd_pdv_phase6/artifacts/paired_requests.csv), [요청·round 구성요소](../sd_pdv_phase6/artifacts/latency_components.csv).
- [물리 GPU 계측](../sd_pdv_phase6/artifacts/physical_profiles.json), [역할별 GPU 수요](../sd_pdv_phase6/artifacts/physical_stage_demand.csv), [Draft actor batching](../sd_pdv_phase6/artifacts/shared_draft_batches.csv).
- [영문 PNG·Vector PDF와 caption](../sd_pdv_phase6/artifacts/figures/), [실제 GPU timeline HTML](../sd_pdv_phase6/artifacts/figures/07_physical_gpu_timeline.html).
- [실행 명령과 환경 override](../sd_pdv_phase6/artifacts/executed_invocations.jsonl), [설정과 소스 해시](../sd_pdv_phase6/artifacts/run_provenance.json), [원자료 SHA-256](../sd_pdv_phase6/artifacts/raw_receipts_sha256.tsv).
- [실행 집계](../sd_pdv_phase6/artifacts/campaign_counts.json), [GPU scope 내역](../sd_pdv_phase6/artifacts/gpu_reservations.csv), [Checkout 보존](../sd_pdv_phase6/artifacts/preservation_final.json), [GPU 복구 검증](../sd_pdv_phase6/artifacts/burner_final.json).
- [고정 부하의 GPU 예산 대조](../sd_pdv_phase6/artifacts/fixed_load_matched_budgets.csv), [SD 설정 대조](../sd_pdv_phase6/artifacts/sd_configuration_matched_axes.csv), [통신 ablation](../sd_pdv_phase6/artifacts/communication_ablations.json), [interference 대조](../sd_pdv_phase6/artifacts/interference_controls.json).

같은 model revision, 데이터 bank, 물리 GPU 집합과 CLI 옵션으로 재실행한다. 기존 출력 경로를 덮어쓰지 않는다. [실행 및 그림 생성 방법](../sd_pdv_phase6/README.md)은 원자료 읽기와 실제 모델 실행을 구분한다.
