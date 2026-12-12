# SD-PDV Phase VII — SD-aware deployment selection and D/V coordination

## Executive summary

- **Track A — `CONDITIONAL_COORDINATION_MOTIVATION`.** DFlash K15, 1K/1,024에서 원격 coordination의 식별된 부분은 두 독립 시작 모두 p50 약 92 ms였다. 초기 KV handoff는 약 58–59 ms였다. 이 비용은 generation latency의 약 2.7%였다. 통신이 PV/D의 성능 차이를 지배한다는 근거는 아니다.
- **Track B — `NO_INCREMENTAL_SD_MODEL_BENEFIT`.** M1과 M2는 사전에 20/21개 case에서 같은 배치를 골랐다. 다르게 선택한 4GPU EAGLE3 case에서 M2의 goodput은 M1보다 9.76% 낮았다. 튜닝된 Native P/DV는 세 독립 시작 모두 128/128건의 SLO를 충족했다.
- **실제로 확인한 배치 선택의 가치.** 3GPU DFlash, QPS 8의 190.578초 trace에서 M1과 M2가 선택한 2P/1DV는 1,531/1,536건을 충족했다. 고정 Agg는 1,340/1,536건을 충족해 90% 기준에 미달했다. 2P/1DV의 goodput은 7.973 req/s였고 Agg는 6.988 req/s였다. 이 이득은 M1과 공유한다.

현재 결과는 Native Agg와 P/DV의 선택을 최적화할 근거를 준다. Round decomposition을 논문의 핵심 기여로 삼을 추가 성능 이득은 확인하지 못했다.

## 연구 범위

두 Track을 독립적으로 검증했다. Track A는 물리 GPU 실행의 경계에서 추가 D/V coordination을 찾는다. Track B는 실행 전에 native Architecture와 worker 배치를 선택한다. Track A의 판정으로 Track B의 모델이나 후보를 바꾸지 않았다.

Phase VI에서는 Graph PV/D가 Native P/DV와 비슷한 토큰 처리량을 보였는데도 스트리밍 SLO를 더 자주 위반했다. 3GPU, DFlash K15, LongBench, QPS 6.4에서 Native는 1,280/1,280건, Graph PV/D는 632/1,280건이 SLO를 충족했다. Phase VI의 그 차이를 모두 통신으로 해석하지 않았다. Phase VII에서는 Target과 Draft의 물리 실행이 끝나는 시점을 추가로 대조했다.

### 환경과 계약

Target은 `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`이다. EAGLE3는 `9629dfce7a4a10564dd48d3e5485c3976095653c`, DFlash는 `9b41424b7109f9c5413454f481b09a82b85333f4`를 사용했다. BF16, vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129 및 NIXL 1.4.1을 유지했다. GPU는 H100 SXM 80 GB다. 메인 serving은 Chunked Prefill과 CUDA Graph를 사용하고 APC를 껐다.

Phase IV `514efa0647`, Phase V `589da794f3`, Phase VI `5daa0ab386`의 기준선과 재현 계약을 사용했다. 새 작업은 Phase VI에서 분기한 별도 worktree에서 수행했다.

Native 비교는 maximum batched tokens 8,192, maximum sequences 32, 보고된 KV 설정 24 GiB를 사용했다. Worker 수와 TP degree는 별도 변수다. 같은 물리 GPU 수를 비교했다. 총 KV 공간이나 복제 weight 크기가 모든 배치에서 같다는 뜻은 아니다.

GPU 0–7의 모든 pair에서 NV18 연결을 확인했다. 배치별 GPU 집합과 실제 worker는 각 `plan.json`에 보존했다. 처음 병렬 실행한 두 배치는 서로 다른 GPU를 사용했다. CPU affinity 일부(47–65)는 겹쳤다. 4초 관측에서 그 구간은 평균 99.33% idle이었다. 이 짧은 관측이 모든 host 간섭을 배제하지는 않는다.

기본 SLO는 TTFT ≤5 s, TPOT ≤33 ms/token, 요청별 positive burst-gap p95 ≤150 ms다. E2E 한도는 5 s + 허용 출력 token 수 ×33 ms다. 정상 완료한 요청만 SLO를 충족할 수 있다. 미완료와 오류는 분모에 남긴다. 배치의 적격 기준은 joint attainment 90%다.

## Track A — 물리 경계를 사용한 D/V 계측

NIXL의 실제 초기 의존성을 KV handoff로 셌다. Raw READ service time과 같은 지표가 아니다. 원격 D/V에서는 CPU 메시지만 센 좁은 범위, 물리 실행 사이에 식별한 추가 처리, 원인을 분리하지 못한 전체 blocking을 구분했다.

1. 동일한 request의 Verify GPU 종료와 Draft GPU 시작을 연결했다.
2. Draft GPU 종료와 다음 Verify GPU 시작을 연결했다.
3. Buffer 준비, control 메시지, 원격 결과 포장과 reply decode가 들어간 구간을 확인했다.
4. 공통 GPU 작업과 겹친 시간을 추가 비용에서 제외했다. 확인하지 못한 queue와 synchronization은 분리된 항목으로 남겼다.

같은 출력 토큰열이어도 초기 handoff 뒤 첫 speculative counter가 다를 수 있었다. DFlash의 1K/64 첫 측정에서는 whole-request accepted-prefix counter를 그대로 짝지을 수 없었다. 이를 삭제하거나 맞는 값으로 바꾸지 않았다. 별도 분석은 Verify 전후의 실제 committed position과 proposal 수가 같은 구간만 연결했다. Pure Draft/Verify batch shape가 같아야 Local–Remote 대조에 들어간다. 이 확인은 proposal ID 전체가 같다는 주장이 아니다.

### 실제로 식별한 비용

다음은 DFlash K15, 2GPU, QPS 1.25에서 출력 길이를 고정한 적격 대조다. Natural EOS의 물리 대조가 아니다. 각 실행의 Clean/Profile/Clean은 80건이다. 표의 요청 수는 두 capture 안에서 lifecycle과 출력이 모두 짝지어진 부분집합이다. 두 배치에 순차로 같은 GPU 자원을 할당했다.

| Input/Output | 짝지은 요청 / 같은 shape cycle | KV handoff p50 | 좁은 반복 메시지 p50 | 식별한 A3 부분합 p50 | Generation 비중 p50 | 요청별 A3/KV 중앙값의 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| 1K/512 | 22 / 815 | 63.611 ms | 48.948 ms | 67.209 ms | 2.35% | [0.819, 1.357] |
| 1K/1,024 | 20 / 1,001 | 57.996 ms | 63.356 ms | 92.038 ms | 2.66% | [1.357, 2.098] |
| 1K/1,024, 독립 재시작 | 21 / 694 | 58.898 ms | 66.961 ms | 92.100 ms | 2.69% | [1.368, 1.896] |

A3 부분합에는 원격 경계의 물리 시작·종료가 확인된 구간만 들어간다. 표의 A3 부분합은 Remote에서 독립적으로 식별한 구간의 합이다. 같은 shape Local–Remote 비교에 들어간 구간의 합이 아니다. 두 종류의 coverage는 첫 1K/1,024 실행에서 각각 중앙값 95.75%와 28.12%였다. 이 정의에서 첫 실행의 20/20건과 적격 재시작의 21/21건에서 A3 부분합이 초기 KV보다 컸다. 1K/512에서는 11/22건이 컸다. 신뢰구간은 각 실행 내 문서 단위 재표집이다. 서버 시작 간 신뢰구간이 아니다. 1K/1,024에서 A3의 E2E 비중 p50은 두 실행 모두 약 2.60%였다.

세 적격 대조의 모든 profile에서 완료, 토큰열 일치, capture record loss 검사를 통과했다. 네 주요 serving 지표의 최대 절대 observer 차이는 3.01%였다. 최대 clean-to-clean 차이는 4.67%였다. 5% 기준은 바꾸지 않았다. 별도 CPU 재계산에서 마지막 적격 재시작의 accounting JSON을 바이트 단위로 재현했다.

1K/1,024의 관측 가능한 원격 경계에서 공통 GPU 시간을 제외한 나머지는 p50 478.933 ms였다. 요청별 generation 비중은 p50 14.56%, p95 16.66%였다. 이 범위에는 원인을 분리하지 못한 대기와 host 작업도 있다. 실제 추가 비용인 92.038 ms와 구분했다. 이 값은 물리 경계를 확인한 구간의 회계상 상한이다. 전체 요청에서 통신을 제거했을 때의 개선량은 아니다.

1K/1,024의 같은 shape cycle에서 Verify 종료→Draft 시작의 중앙값은 Native 0.641 ms, Graph PV/D 2.655 ms였다. Draft 종료→다음 Verify 시작은 0.025 ms와 1.434 ms였다. 관측 차이에는 packing 외에 실행 재개와 분류하지 못한 대기가 포함된다. 차이 전체를 NVLink나 프로토콜 service time으로 해석하지 않았다.

첫 실행의 1,001개 같은 shape cycle에서 Verify kernel time의 평균은 Native 13.338 ms, Graph PV/D 13.337 ms였다. Graph에서 물리 경계 안에 식별한 추가 원격 처리의 cycle별 중앙값은 V→D 0.165 ms, D→V 0.425 ms였다. 이는 endpoint가 확인된 DMA service time이 아니다.

같은 shape cycle만 합산하면 첫 실행과 독립 재시작의 요청별 원격–로컬 경계 차이 p50은 각각 150.148 ms [110.523, 181.325]와 123.465 ms [75.664, 138.643]였다. 대괄호는 문서 단위 bootstrap 95% CI다. 이 cycle 부분집합에서 명시적으로 식별한 A3 부분합 p50은 각각 30.216 ms와 21.317 ms였다. 차이 전체는 추가 원격 통신으로 분류할 수 없다. Table의 약 92 ms는 더 넓은 원격 물리 경계를 합산한 값이다.

1K/1,024의 기존 Target blocking 관측값 p50은 2,148.827 ms였다. 요청과 연결한 Target kernel과 겹친 구간의 p50은 2,125.837 ms였다. 물리 kernel을 먼저 분류한 뒤 기존 blocking 항목에 남은 값은 p50 20.581 ms였다. 세 값은 요청별 계산의 중앙값이다. 중앙값끼리의 차이로 새 비용을 추정하지 않았다.

E2E residual p95는 Native에서 0.828%였다(21건). Graph PV/D에서는 0.290%였다(20건). 두 배치의 TTFT와 E2E closure error p95는 수치 정밀도 범위에서 0%였다. Residual을 포함한 시간 구간이 닫혔다는 뜻이다. 원인 분해가 완전하거나 실제 지연이 줄었다는 뜻은 아니다.

동일 요청의 NIXL backend READ service는 p50 23.219 ms였다. 초기 exposed KV handoff의 57.996 ms와 다른 범위다. CUPTI에서 원격 DMA 양 끝을 식별하지 못한 행은 raw transfer latency를 미측정으로 남겼다.

Graph PV/D의 초기 Draft feature payload는 protocol 기록에서 1K 입력당 41,943,040 bytes였다(20건). 32K 입력의 별도 대조에서는 1,342,177,280 bytes였다(3건). 이는 초기 payload 크기다. GPU DMA가 전송한 byte 수나 초기 Draft 준비 지연이 아니다. 반복 A3 부분합에는 초기 준비를 넣지 않았다.

1K/64 첫 capture는 Diagnostic이다. Native의 TTFT clean-to-clean 차이는 7.86%였다. Graph PV/D의 TTFT observer 차이는 8.70%였다. 두 배치가 모두 80건을 완료했어도 5% 관문을 통과하지 않았다.

32K/64, DFlash K15, QPS 0.65의 반대 조건도 계측했다. 두 배치의 물리 계측은 5% 관문을 통과했다. 전체 출력은 30/30건 일치했다. 그러나 공통 capture에 완전한 요청은 3건뿐이었다. 같은 batch shape를 가진 cycle은 없었다(65개 후보 제외). 이 3건에서 초기 exposed KV p50은 444.685 ms였다. 좁은 반복 메시지는 13.012 ms, 원격 A3 부분합은 12.200 ms였다. A3 부분합은 같은 형상의 비교에서 계산한 값이 아니다. 원격 경계 coverage p50은 66.67%였다. 이 결과는 긴 입력에서 초기 KV가 클 수 있다는 반대 증거다. 전체 비용의 인과적 역전이나 독립 반복을 입증하지는 않는다.

DFlash 1K/1,024의 첫 재시작은 다른 프롬프트 구간을 사용했다. 21건의 A3 부분합은 p50 91.081 ms였다. 초기 KV는 58.999 ms였다. 방향은 첫 실행과 같았다. 그러나 Graph PV/D TTFT의 observer 차이는 5.45%였다. 이 재시작은 Diagnostic으로 남겼다. 추가 방향별 DMA marker를 끈 별도 재시작은 적격이었다. 같은 5% 관문을 사용했다. 이 재시작은 표의 마지막 행이다.

4K/64에서는 24건에서 초기 KV p50 55.782 ms, A3 부분합 p50 16.854 ms를 관측했다. Native TTFT observer 차이가 12.87%였다. 이 값은 Diagnostic이다.

16K/64의 DFlash 대조에서는 11건과 같은 shape cycle 222개를 짝지었다. 초기 KV는 p50 212.347 ms였다. 원격 A3 부분합은 p50 18.258 ms였다. Native TTFT의 observer 차이 5.78%로 인해 이 비교도 Diagnostic으로 남겼다.

EAGLE3 K5의 1K/512, QPS 0.67 재시도에서는 동일 shape cycle 36개를 짝지었다. Native 계측은 적격이었다. Graph PV/D는 TPOT의 clean-to-clean 차이 11.75%, observer 차이 10.15%로 제외했다. 이 조건을 EAGLE3의 적격 crossover 증거로 사용하지 않는다.

EAGLE3 K5, 1K/1,024, QPS 1.0에서는 두 배치가 5% 계측 관문을 통과했다. 64/64건의 출력이 일치했다. 공통 capture에서 6건의 요청 경계를 확인했다. 동일 batch shape cycle은 없었다(1,744개 제외). 이 6건의 초기 KV p50은 68.554 ms였다. 좁은 메시지는 166.441 ms였다. 원격 A3 부분합은 237.629 ms로 generation의 2.22%였다. 이 값은 적격 profile에서 관측한 요청 단위 증거다. EAGLE3의 동일 shape 비교나 인과적 crossover를 입증하지는 않는다.

Track A 판정은 `CONDITIONAL_COORDINATION_MOTIVATION`이다. 1K/1,024 DFlash에서 추가 원격 작업의 부분합이 초기 KV보다 커지는 현상을 적격 재시작에서 확인했다. 식별한 비용은 generation의 약 2.7%였다. 선행 Target compute와 분리하지 못한 대기를 원격 통신으로 합치지 않았다. 이 증거만으로 통신이 PV/D의 전체 성능 차이를 지배한다고 판단하지 않는다.

새 물리 대조는 동일 TP의 Native P/DV와 Graph PV/D를 사용했다. Agg와 PD/V에 대해 같은 물리 짝짓기 결과를 얻지 않았다. Graph의 mapped-host 경계를 해부했지만 peer transport와 event-driven 대안을 새로 대조하지 않았다. 따라서 남은 비용이 모델 분리의 필연적 비용인지, 구현에서 줄일 수 있는 비용인지 정량적으로 구분하지 못했다. 그래프의 DFlash 점 사이에는 관측하지 않은 crossover를 보간하지 않았다.

## Track B — 예측과 실제 배치 선택

M0·M1·M2는 동일한 입력 계약과 후보를 사용한다. M0는 사전에 알 수 있는 길이, 부하, arrival pattern과 topology를 사용한다. M1은 전체 DV 물리 수요와 historical generation throughput을 추가한다. M2는 K와 예측한 accepted-prefix 분포를 사용한다. Round 비용은 확정된 token 진행량으로 정규화한다. Accepted Draft token과 사용자에게 확정한 output token을 구분했다.

M1은 같은 방법과 K의 historical service demand를 조회할 수 있다. 다만 회귀 입력에서 K를 별개 변수로 주거나 accepted-prefix 분포를 나누지 않는다. M2를 장식적인 SD label과 비교하지 않았다.

회귀 모델은 TTFT, TPOT, E2E와 요청별 burst-gap tail을 예측한다. 과거에 같은 요청에서 함께 관측한 오차 벡터를 이용해 joint SLO를 계산한다. 서로 다른 SLO 항목의 통과율을 곱하지 않는다. 학습과 모델 선택은 새 held-out 서빙 전에 끝낸다. 최소 attainment 90%를 예측한 후보만 적격으로 표시한다. 예측 goodput이 5% 이내이면 경험적 하한을 확인하고 TTFT p95로 동률을 해소한다. 적격 후보가 없으면 best effort를 별도 기록한다.

계측 적격 물리 자료를 보존하고 Diagnostic을 학습용 물리 label로 사용하지 않았다. 90:10 history 분할은 original document, source ID 및 prompt hash를 검사한다. LongBench v1에서 이전 실험에 사용하지 않은 긴 문서가 부족했다. 새 16K/128 및 32K/64 자료는 [LongBench v2](https://arxiv.org/abs/2412.15204)의 고정 revision에서 구축했다. 실제 문서의 양끝을 잘랐다. 원래 Benchmark의 정답률을 재현하는 비교가 아니다.

TriInfer는 historical replay로 E/P/D의 instance 수를 고른다. 원문의 평가는 데이터의 10%를 history에 쓰고 나머지를 평가한다. 이번 90:10 분할은 그 비율과 반대다. [TriInfer 원문](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf)과 Phase VII의 차이를 유지했다. [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)와 [TaiChi](https://arxiv.org/abs/2508.01989)의 기존 capacity 및 SLO 기반 선택을 약한 기준선으로 취급하지 않았다.

나머지 비교 범위는 [재현 문서](../sd_pdv_phase7/README.md)와 [측정 계약](../sd_pdv_phase7/EVALUATION.md)에 있다.

### History 및 정합성

| History | 수집 방식 | Cohort | Offered requests |
|---|---|---:|---:|
| A | 낮은 부하의 통제 calibration | 30 | 720 |
| B | 동일 Runtime의 과거 online serving | 880 | 159,784 |
| C | 문서 단위 90:10 분할의 history 90% | 233 | 16,832 |

각 숫자는 학습 전 추출한 기록의 수다. 서로 다른 문서의 수나 새 Phase VII 실행 수와 같지 않다. C는 LongBench v1 계열 1,555개 학습 문서와 173개 held-out 문서, LongBench v2의 415개 학습 문서와 46개 held-out 문서로 나눴다. 이전 bank를 재사용하는 history는 held-out의 원문 ID와 프롬프트 해시를 검사했다. Held-out 지속 서빙에서는 프롬프트를 반복했다. 각 지속 조건의 고유 LongBench 문서는 50개다.

History A는 고립된 kernel의 batch-size sweep이 아니다. 실제 serving에서 낮은 부하로 shape를 통제한 calibration이다. History B의 높은 historical token throughput은 generation capacity의 근사 입력이다. 포화점을 직접 측정한 값이 아니다. 일부 과거 문서가 새 테스트 후보와 겹쳤을 때 분할을 다시 검증했다. 제외 검사를 통과한 자료만 최종 fitting에 사용했다.

새 동일 TP Greedy 대조 58건 중 54건을 통과했다. 3GPU의 P-TP2/DV-TP1은 EAGLE3 K5와 DFlash K15 모두에서 제외했다. 두 방식에서 W4는 9/32건, W6는 17/32건의 토큰열만 일치했다. 원인은 분리하지 않았다. 반대 비대칭인 P-TP1/DV-TP2를 같은 이유로 제외하지 않았다. 4GPU 32K 대조에서는 Agg DP4, Agg TP2×DP2, 2P/2DV가 각각 32/32건 일치했다. 정합성 판정은 batch-invariant Greedy의 범위다. Stochastic exactness는 검증하지 않았다.

Held-out 서빙은 같은 프롬프트와 EOS/출력 한도를 사용한다. 일반 CUDA Graph 서빙의 Natural EOS 출력 길이는 배치에 따라 다를 수 있다. 예를 들어 3GPU QPS 6.4의 실제 출력 p50은 Native AR Agg 174 tokens, SD Agg 205 tokens였다. 이 비교는 같은 서비스 계약의 E2E 비교다. 토큰 진행이나 compute만 분리한 비교는 아니다.

Phase V에서 정합성이 보류된 PD/V와 TP4 계열은 비교에 승격하지 않았다. Graph PV/D는 Phase V/VI의 적격 기법 이식을 사용한 외부 architecture 대조다. MineDraft, StarSD, SwiftSpec 또는 SPECTRE의 전체 재현은 아니다. Mixed Agg+P/DV도 이번에는 실행하지 않았다.

### 개발 데이터 검증

23개 사전 분리 scenario의 163개 cohort로 회귀와 국소 이웃 혼합을 비교했다. M0·M1·M2에서 모두 0.55 혼합을 골랐다. p95 latency의 median absolute log error는 M0 0.1992, M1 0.1373, M2 0.1326이었다. Joint attainment MAE는 각각 3.77, 3.79, 3.81 percentage points였다. M2는 개발 latency 오차를 조금 줄였지만 attainment 오차를 줄이지 않았다.

같은 30개 cohort 예산으로 History A/B/C를 각각 학습했을 때 개발 attainment MAE는 5.11, 4.98, 5.03 percentage points였다. p95 latency의 median absolute log error는 0.4211, 0.2203, 0.3120이었다. 동일 프롬프트를 사용한 A/B 30쌍만 비교하면 attainment MAE는 A 5.11, B 5.18 percentage points였다. 따라서 이 개발 비교만으로 online history가 모든 지표에서 우수하다고 판단하지 않는다.

최종 M0·M1·M2는 History B와 C의 1,113개 cohort를 각각 사용했다. M1과 M2는 적격 물리 anchor 8개와 KV 기록 18개를 사용했다. M2의 마지막 fit은 CPU에서 2.68초였다. 21개 case에서 M2의 예측과 후보 순위 계산은 p50 20.7 ms, 최대 129.9 ms였다. 이 시간에는 GPU calibration, 입력 bank 준비, 검증용 모델 fitting, 서버 startup이 포함되지 않는다.

Held-out 실행 전에 21개 case의 후보, 예측, 기준선 및 입력을 봉인했다. M1과 M2는 best-effort를 포함해 20/21개 배치가 같았다. 유일하게 다른 조건은 4GPU EAGLE3 K5, 16K/128, QPS 3.6이다. M1은 Agg DP4, M2는 Agg TP2×DP2를 골랐다. 이 차이는 사전 예측이다. 실제 서빙 결과와 구분한다.

### 5GPU sustained 대조

DFlash K15, LongBench Natural EOS, QPS 10.5다. 모든 배치는 같은 204.967초 arrival trace에서 2,048/2,048건을 완료했다. M0·M1·M2가 고른 배치는 모두 Agg DP5다.

| 배치 | SLO 충족 / Offered | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Agg DP5 | 1,992 / 2,048 | 9.627 | 525.333 | 8.609 | 2,678.050 |
| 1P/4DV | 60 / 2,048 | 0.186 | 108,436.092 | 4.577 | 109,081.755 |
| 2P/3DV | 2,047 / 2,048 | 9.872 | 1,391.649 | 5.818 | 2,856.873 |
| 3P/2DV | 2,045 / 2,048 | 9.884 | 848.948 | 7.467 | 2,841.272 |
| 4P/1DV | 1,963 / 2,048 | 9.289 | 3,205.662 | 17.227 | 7,213.344 |
| Graph 4PV/1D | 1,760 / 2,048 | 8.475 | 708.073 | 17.002 | 4,904.923 |
| Native AR Agg DP5 | 2,022 / 2,048 | 9.616 | 524.151 | 17.438 | 7,299.798 |
| Native AR 3P/2D | 2,046 / 2,048 | 9.720 | 828.509 | 16.789 | 7,968.090 |

1P/4DV의 Prefill 대기열은 steady 구간에서 초당 3.255건씩 늘었다. Decode 대기열의 기울기는 −0.002건/s였다. 좋은 TPOT만으로는 이 배치의 SLO를 설명할 수 없다. 반면 튜닝된 2P/3DV는 Agg보다 goodput이 높았다. Agg는 TTFT와 E2E가 더 낮았다. Native AR 3P/2D의 goodput은 Agg SD와 비슷했다. 그러나 같은 3:2 배치에서 DFlash의 TPOT와 E2E는 AR보다 낮았다. Graph 4PV/1D는 90% 적격 기준을 통과하지 못했다. 이 절충은 5GPU에서 worker allocation의 가치를 보여 준다. M1과 같은 배치를 실행했으므로 M2만의 이득은 아니다. 이 표의 각 배치는 독립 시작 1회다.

별도로 5GPU DFlash K15, 1K/512, QPS 17에서 N128 ×3 independent starts를 실행했다. 5개 Native SD 배치는 각각 384/384건이 SLO를 충족했다. M1과 M2가 함께 선택한 Agg의 median goodput은 12.335 req/s였다. 튜닝된 1P/4DV는 12.228 req/s였다. TTFT p95의 반복 중앙값은 각각 65.987 ms와 162.657 ms였다. AR Agg는 한 번의 실행에서 10.254 req/s였다. 이 조건의 arrival window는 8.592초에 불과했다. 지속 가능한 QPS 17이나 지속 부하에서의 이득을 뜻하지 않는다.

### 3GPU held-out 재현: QPS 6.4

DFlash K15, LongBench Natural EOS에서 200.739초 동안 1,280건이 도착했다. 모든 배치는 1,280/1,280건을 완료했다. M1과 M2는 모두 Agg DP3을 골랐다.

| 배치 | SLO 충족 / Offered | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Agg DP3 | 1,204 / 1,280 | 5.933 | 537.777 | 11.760 | 2,895.118 |
| 튜닝된 2P/1DV | 1,278 / 1,280 | 6.272 | 1,005.083 | 9.507 | 3,543.572 |
| Graph 2PV/1D | 781 / 1,280 | 3.815 | 983.930 | 31.640 | 7,536.818 |
| Native AR Agg DP3 | 1,252 / 1,280 | 6.095 | 533.495 | 20.489 | 7,428.700 |

M2의 goodput은 튜닝된 2P/1DV보다 5.40% 낮았다. TTFT와 E2E는 더 낮았다. Graph 2PV/1D에서는 496/1,280건이 요청별 burst-gap SLO를 위반했다. TPOT 한도 위반은 61건이었다. 위반 항목은 중복될 수 있다. Graph PV/D의 streaming 열세를 다른 held-out 문서에서 재현했다. 이 차이 전체를 A3로 설명할 수는 없다.

QPS 6.4의 별도 N128 ×3 대조에서 Agg의 SLO 충족 건수는 115/128, 114/128, 116/128이었다. 두 번 90%를 밑돌았다. 2P/1DV는 세 번 모두 128/128건을 충족했다. Goodput 중앙값은 Agg 5.276 req/s, 2P/1DV 5.712 req/s였다. 이 대조의 arrival window는 20.249초였다.

QPS 8.0, 190.578초의 별도 trace에서는 M1과 M2가 2P/1DV를 골랐다. 이 배치의 SLO 충족은 1,531/1,536건이었다. Goodput은 7.973 req/s였다. 고정 Agg SD는 1,340/1,536건과 6.988 req/s였다. Native AR Agg는 1,436/1,536건과 7.399 req/s였다. Graph 2PV/1D는 372/1,536건과 1.920 req/s였다. 2P/1DV의 TTFT p95는 1,323.960 ms였다. 고정 Agg SD의 554.879 ms보다 높았다. 두 모델이 동일한 튜닝 P/DV 기준선을 실행했으므로 이 결과는 M2의 독립 이득이 아니다.

QPS 8.0의 2P/1DV는 고정 Agg의 goodput보다 14.10% 높았다. AR의 historical allocation을 SD에 옮긴 B7은 이 조건에서 Agg를 골랐다. 따라서 B7의 실제 결과는 고정 Agg와 같다. 4GPU QPS 9.5의 B7은 M1·M2와 같은 Agg TP2×DP2를 골랐다. AR 배치 전이가 항상 실패한다는 결론은 아니다.

### M1과 M2가 달랐던 유일한 선택

4GPU EAGLE3 K5, 16K/128, QPS 3.6에서 같은 34.433초 trace로 N128 ×3 independent starts를 수행했다. M1은 Agg DP4에 98.59% attainment를 예측했다. M2는 Agg TP2×DP2에 93.10%를 예측했다. 실제 결과는 다음과 같다. 지연과 goodput은 세 독립 실행의 중앙값이다.

| 배치 | 실행별 SLO 충족 (각 N128) | 합계 | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) |
|---|---|---:|---:|---:|---:|
| M1: Agg DP4 | 111, 111, 110 | 332 / 384 | 3.114 | 824.669 | 14.314 |
| M2: Agg TP2×DP2 | 97, 99, 99 | 295 / 384 | 2.810 | 838.682 | 16.107 |
| 튜닝된 2P/2DV | 128, 128, 128 | 384 / 384 | 3.484 | 2,985.336 | 6.585 |

세 배치 모두 모든 요청을 완료했다. M1·M2의 위반은 모두 요청별 positive burst-gap 한도에서 발생했다. 이 한도를 넘은 요청은 각각 52건과 89건이었다. M2의 median goodput은 M1보다 9.76% 낮았다. 두 모델 모두 90% 적격을 과대 예측했다. 이 결과는 burst-gap 예측의 한계를 보여 준다. TP collective이나 특정 Runtime 내부 비용을 원인으로 분리한 실험은 아니다.

같은 4GPU 조건의 Native AR 2P/2D도 90% 기준을 충족했다. 한 번의 AR 시작에서 goodput은 3.519 req/s였다. SD의 3회 중앙값과 AR의 단일 시작을 반복 승리로 비교하지 않는다.

이 조건에서 K 제외, acceptance 제외, round 모델 제외 ablation은 각각 Agg DP4를 선택했다. 같은 배치의 실제 332/384건을 공유한다. 불확실성 tie-break를 없애거나 burst-gap 입력을 없앤 선택은 Agg TP2×DP2에 머물렀다. P/DV만 허용한 worker-only는 3P/1DV를 골라 90% 기준은 충족했으나 튜닝된 2P/2DV보다 goodput이 낮았다. 한 조건의 ablation으로 특정 입력이 일반적으로 나쁘다고 해석하지 않는다.

### 2GPU 단기 대조

DFlash K15, 4K/256, QPS 3.65에서는 Agg DP2를 골랐다. 비교한 모든 배치는 128/128건이 SLO를 충족했다. Agg DP2의 TTFT p95는 174.714 ms, goodput은 3.609 req/s였다. Agg TP2는 TTFT p95 208.004 ms, goodput 3.659 req/s였다.

DFlash K15, 1K/1,024, QPS 3.2에서는 M1과 M2가 Agg TP2를 골랐다. Agg DP2와 TP2 모두 128/128건이 SLO를 충족했다. TP2의 E2E p95는 3,560.253 ms였고, DP2의 E2E p95는 4,935.094 ms였다. Goodput은 각각 3.076 req/s와 3.017 req/s였다. 이 두 조건은 1회 시작의 단기 관측이다.

### 4GPU sustained 대조: QPS 9.5

DFlash K15, LongBench Natural EOS에서 183.887초 동안 1,792건이 도착했다. 모든 배치는 1,792/1,792건을 완료했다. M1과 M2는 Agg TP2×DP2를 골랐다.

| 배치 | SLO 충족 / Offered | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Agg TP2×DP2 | 1,741 / 1,792 | 9.399 | 403.339 | 14.455 | 2,844.095 |
| Agg DP4 | 1,687 / 1,792 | 9.082 | 531.589 | 12.523 | 3,134.686 |
| 튜닝된 2P/2DV | 1,790 / 1,792 | 9.582 | 1,258.281 | 6.994 | 3,135.197 |
| Graph 3PV/1D | 1,109 / 1,792 | 5.931 | 820.059 | 29.753 | 6,811.406 |
| Native AR 2P/2D | 1,790 / 1,792 | 9.454 | 1,187.962 | 16.304 | 8,266.149 |

M1·M2의 배치는 튜닝된 2P/2DV보다 TTFT가 낮았다. Goodput은 1.91% 낮았다. 같은 2:2 배치에서 DFlash는 AR보다 TPOT와 E2E가 낮았다. 이 비교는 같은 arrival trace의 독립 시작 1회이며, 모든 4GPU workload에 대한 우위를 뜻하지 않는다.

09:11 KST에 명령 실행 서비스가 재시작해 두 GPU 예약이 종료됐다. 당시 완료된 4GPU Agg DP4와 TP2×DP2의 요청 및 배치 기록을 다시 검증해 보존했다. 중단된 세 4GPU Native 배치만 같은 lock으로 재실행했다. 2GPU의 중단된 AR cohort에는 유효한 결과가 없어서 해당 묶음부터 재개했다. 서빙 설정, workload, arrival trace 및 모델 선택은 바꾸지 않았다.

### 동일 trace의 K 대조

학습용 Phase VI 물리 anchor는 K별 Draft와 Verify 수요가 달라질 수 있음을 보여 준다. EAGLE3 K3/K5/K7의 Draft 수요는 각각 0.0973, 0.1635, 0.2279 GPU-ms/committed token이었다. Verify 수요는 0.6117, 0.5456, 0.4781 GPU-ms/committed token이었다. 합은 0.7090, 0.7091, 0.7060으로 비슷했다. 이 숫자는 Phase VII의 새 물리 계측이 아니다.

3GPU, 1K/512, QPS 14에서 DFlash K7과 K15를 같은 128개 요청으로 실행했다. Agg에서 Draft acceptance는 37.34%에서 20.90%로 낮아졌다. 그러나 committed token당 Verify round도 0.2776에서 0.2434로 줄었다. Acceptance 비율만으로 실제 Verify round 수의 방향을 알 수 없었다.

두 K에서 공통으로 계측한 Agg, 1P/2DV, 2P/1DV는 모두 128/128건이 SLO를 충족했다. 공통 후보의 goodput 1위는 두 K에서 모두 Agg였다. K15만 계측한 P-TP1/DV-TP2는 K15 Agg보다 goodput이 높았다. 이 후보의 K7 대조가 없으므로 K에 따른 배치 순위 역전으로 해석하지 않는다.

3GPU, 1K/512, QPS 12의 EAGLE3 동일 trace에서도 공통 후보의 1위는 K3와 K7에서 모두 Agg였다. Agg의 Draft acceptance는 40.06%에서 20.14%로 낮아졌다. Committed token당 Verify round는 0.4541에서 0.4156으로 줄었다. Agg의 goodput은 10.264 req/s에서 9.938 req/s로 낮아졌다. 두 K의 공통 후보는 각각 128/128건이 SLO를 충족했다. 두 K 대조 모두 독립 반복과 지속 부하가 없는 단기 관측이다.

### 적격 배치를 찾지 못한 32K case

4GPU, DFlash K15, 32K natural short QA, QPS 3.3에서 M0·M1·M2는 모두 `NO_FEASIBLE_CONFIGURATION`을 반환했다. 실행한 Native SD 후보에서 가장 많은 SLO 충족 건수는 16/128이었다. Native AR 대조도 90%에 도달하지 못했다. 사전 예측과 실제 부적격 판정이 일치했다.

### 실제 SLO 입력 변경과 동일 부하 대조

3GPU DFlash K15, QPS 6.4에서 TTFT 2 s, TPOT 20 ms/token, burst gap 100 ms를 사전에 설정하고 다시 실행했다. E2E 계약과 90% 적격 기준은 유지했다. M1·M2는 Agg DP3을 골랐다. 실제로는 112/128건만 충족했다. 튜닝된 2P/1DV는 127/128건을 충족했다. 두 배치의 TPOT p95는 각각 16.864와 8.087 ms/token이었다. 요청별 burst-gap p95의 집단 p95는 각각 198.934와 61.937 ms였다. 좋은 TTFT만으로는 엄격한 streaming SLO의 적격성을 보장할 수 없었다.

별도 4GPU DFlash mixed burst 조건은 QPS 7.8, 16.891초, 16개 고유 프롬프트의 N128이다. TTFT 2 s와 burst gap 100 ms를 사전에 적용했다. M1·M2가 고른 Agg TP2×DP2는 128/128건을 충족했다. Goodput은 7.267 req/s, TTFT p95는 180.503 ms였다. 튜닝된 2P/2DV도 128/128건을 충족했다. Goodput은 7.128 req/s, TTFT p95는 502.504 ms였다. 이 관측은 단일 시작의 단기 비교다. 동일 부하의 SLO만 바꾼 대조는 아니다.

동일 LongBench bank와 20.249초 arrival trace를 사용한 고정 QPS 6.4 대조에서는 3GPU의 2P/1DV, 4GPU의 Agg TP2×DP2, 5GPU의 Agg DP5가 해당 GPU 예산에서 적격 goodput 1위였다. Goodput은 각각 5.712, 5.980, 5.860 req/s였다. 3GPU 결과는 세 시작의 중앙값이다. 4·5GPU는 각 한 번 실행했다. QPS와 입력을 고정했지만 배치 후보와 반복 수는 GPU 예산에 따라 다르다. 4GPU에서 5GPU로 늘리면 지속 용량이 감소한다는 뜻이 아니다.

측정된 run에 SLO만 바꾼 Offline sensitivity도 별도로 보존했다. 같은 요청의 joint 결과를 다시 계산했다. 실제 배치를 다시 실행한 결과가 아니다.

예를 들어 3GPU QPS 6.4의 지속 trace에서 burst gap 150 ms와 90% 기준을 고정했다. TTFT 1 s에서 TPOT 한도가 10 ms/token이면 Agg DP3이 적격 1위였다(1,172/1,280건, 5.776 req/s). TPOT 한도가 33 ms/token이면 2P/1DV가 적격 1위였다(1,213/1,280건, 5.953 req/s). TTFT를 0.5 s로 줄인 조합은 계측한 Native 후보 중 적격 배치가 없었다.

### 6·8GPU의 단기 확장

두 확장은 Phase VI에서 동일 TP Greedy를 통과한 Native DFlash K15 후보로 제한했다. 새 8GPU TP4/TP8, AR 또는 Graph PV/D 기준선은 이 확장에서 검증하지 않았다. 각 배치의 arrival window는 180초보다 짧다.

6GPU QPS 12.5, 10.477초 N128에서 M1과 M2는 Agg TP2×DP3을 선택했다. 이 배치는 119/128건을 충족했고 goodput은 9.977 req/s였다. Agg DP6은 124/128건, 10.509 req/s였다. 3P/3DV와 4P/2DV는 모두 128/128건을 충족했다. Goodput은 각각 10.451과 10.433 req/s였다. 두 P/DV 배치의 goodput은 Agg DP6과 1% 이내였다. Agg DP6의 TTFT p95는 529.589 ms였다. 3P/3DV의 TTFT는 더 높았고(986.094 ms), TPOT는 더 낮았다(5.900 대 7.967 ms/token).

8GPU QPS 16, 8.182초 N128에서 M1과 M2는 Agg TP2×DP4를 선택했다. 이 배치는 128/128건을 충족했고 goodput은 14.106 req/s였다. 측정한 범위에서 가장 높았다. Agg DP8은 125/128건, 13.113 req/s였다. 4P/4DV는 128/128건, 13.288 req/s였다. Agg TP2×DP4의 TTFT p95는 343.261 ms였다. 4P/4DV는 TTFT가 더 높았지만(981.527 ms) TPOT가 더 낮았다(5.515 대 6.068 ms/token). 단일 시작의 결과다. 16 req/s를 지속 처리할 수 있다는 뜻이 아니다.

### Held-out 예측 정확도와 선택 성능

같은 topology의 반복은 먼저 요약했다. 각 행은 실제 실행한 Native case–layout 조합을 같은 수만큼 평가한다. 지연 오차는 측정 p95 대비 절대 상대 오차의 중앙값이다. Attainment 오차는 percentage points(pp)로 표시한다. False feasible의 분모는 모델이 적격이라고 예측한 조합이다. 반복 조합은 모든 등록 시작이 기준을 통과해야 실제 적격이다.

| 모델 | 조합 | TTFT 오차 | TPOT 오차 | E2E 오차 | Burst-gap 오차 | Attainment MAE | Goodput MAE (req/s) | False feasible | 적격 precision / recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 87 | 27.45% | 32.42% | 35.29% | 20.14% | 6.67 pp | 0.609 | 6/72 | 91.67% / 92.96% |
| M1 | 87 | 19.89% | 20.38% | 15.72% | 16.74% | 5.32 pp | 0.441 | 5/74 | 93.24% / 97.18% |
| M2 | 87 | 20.16% | 16.93% | 16.59% | 16.53% | 5.55 pp | 0.452 | 6/75 | 92.00% / 97.18% |

M2는 M1보다 TPOT와 burst-gap p95의 오차를 줄였다. 그러나 joint attainment와 goodput의 MAE는 개선하지 못했다. 배치의 적격성을 결정하려면 여러 SLO의 요청 단위 위반을 함께 예측해야 한다. P95 오차가 작아져도 정확한 배치 선택을 보장하지 않는다.

Offline candidate Oracle은 같은 case에서 모든 시작이 SLO를 충족한 Native 후보 중 실측 goodput 1위다. 외부 Graph PV/D와 Native AR은 별도 강한 기준선이다. Oracle 적격 후보가 없는 32K case는 Oracle 분모에서 제외했다. Near-optimal은 실제 적격이고 Oracle 대비 goodput 손실이 5% 이내인 선택이다. Top-3는 사전에 예측한 순위다. Regret은 `(oracle − choice) / oracle`로 계산했다.

| 모델 | 선택 실행 / 등록 | 실제 적격 / 실행 | Family 일치 / 비교 | Topology 일치 / 비교 | Top-3 / 비교 | Near-optimal / 비교 | 지속 적격 / 실행 | 지속 적격의 regret 중앙값 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 21/21 | 16/21 | 12/20 | 10/20 | 19/20 | 13/20 | 3/4 | 5.21% (n=3) |
| M1 | 21/21 | 17/21 | 12/20 | 10/20 | 20/20 | 15/20 | 4/4 | 2.26% (n=4) |
| M2 | 21/21 | 17/21 | 12/20 | 10/20 | 20/20 | 15/20 | 4/4 | 2.26% (n=4) |

이 수치에 들어간 held-out 결과는 물리 시작 161회와 68,864건의 요청이다. 68,864건을 완료했다. 시작은 Native SD 115회, 그래프 PV/D 6회, Native AR 40회다. 같은 layout을 고른 모델은 같은 요청 기록으로 평가했다. 모델별 합을 더해 독립 실행 수를 늘리지 않았다. 미완료 증거는 별도로 보존했다.

### Ablation, History 및 Acceptance Oracle

아래는 사전에 고정한 모델과 정책의 결과다. K와 acceptance를 뺀 모델은 같은 history로 다시 학습했다. Round를 뺀 모델은 같은 aggregate M1과 같다. Topology 제한과 불확실성 변경은 같은 fit의 선택 정책만 바꾼다. Burst-gap 없이 선택한 배치도 원래 ground-truth SLO로 채점했다.

| 구성 | 실제 적격 / 실행 | Near-optimal / Oracle 비교 | 지속 적격 / 실행 | 지속 적격의 regret 중앙값 |
|---|---:|---:|---:|---:|
| M2 | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| K 제외 | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| Acceptance 제외 | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| Round 제외 (M1) | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| Uncertainty tie-break 제외 | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| Architecture-only | 16/21 | 13/20 | 3/4 | 5.21% (n=3) |
| Worker-only | 19/21 | 18/20 | 4/4 | 0.00% (n=4) |
| Burst-gap 제외 | 16/21 | 14/20 | 3/4 | 2.61% (n=3) |
| History A | 16/21 | 13/20 | 3/4 | 5.21% (n=3) |
| History B | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |
| History C | 16/21 | 14/20 | 3/4 | 2.61% (n=3) |
| Historical average | 17/21 | 15/20 | 4/4 | 2.26% (n=4) |

History A/B/C의 held-out ablation은 각 source의 전체 기록을 사용하므로 학습량이 다르다. History B의 지속 결과가 C보다 좋았지만, 이 비교에 수집 방식만의 인과 효과를 부여하지 않는다. 같은 cohort 예산의 비교는 개발 검증 표와 구분한다. P/DV만 허용한 대조는 지속 case에서 강했다. 이것은 사전 등록한 제한 정책의 결과다. 그 대조를 보고 본 M2의 배치를 바꾸지 않았다.

실제 배치와 분리한 M3는 사후 Agg 시작의 관측 acceptance를 M2에 입력했다. 21개 case에서 4개의 선택이 바뀌었다. 미래 정보를 사용한 결과라 실제 배치 방법의 성능이 아니다. 4GPU EAGLE3에서는 Agg DP4로 바뀌었지만 90%에는 도달하지 못했다. 3GPU 엄격 SLO에서는 2P/1DV로 바뀌었다. 후자는 해당 후보의 실제 대조에서 127/128건을 충족했다. 정보가 도움이 되는 조건이 존재하지만 본 M2가 이를 사전에 실현한 것은 아니다.

Acceptance 비율의 요청 가중 MAE는 historical average 12.59 pp, workload-conditioned 8.15 pp, 과거 완료 건만 사용한 update 9.61 pp였다. 같은 Agg 참조들의 8,832건을 계산했다. 문서 수가 아니라 완료 요청 수다. Update는 이미 끝난 요청의 통계를 사후 재생했다. 실행 중 배치를 재구성하거나 실제 배치에서 이득을 확인한 실험이 아니다.

Startup과 warm-up은 SLO-goodput 분모에 넣지 않았다. 배치별 startup, GPU peak memory, output 길이, queue 변화와 전체 latency 통계는 Online CSV에 보존했다. 같은 시나리오의 같은 배치를 여러 정책이 골랐으면 측정된 단일 startup을 공유한다.

## 해석과 다음 단계

Track A는 반복하는 D/V 경계에 추가 비용이 있음을 보였다. DFlash의 긴 출력에서는 그 일부만으로도 초기 KV보다 컸다. 그러나 맞춘 일반 Verify compute는 비슷했고, 사용자 지연 차이의 대부분을 추가 통신으로 배정하지 못했다. 긴 입력·짧은 출력의 반대 관측도 보존했다. D/V locality는 합리적인 후보 축소 원칙이다. PV/D나 PD/V가 모든 환경에서 열등하다는 정리는 아니다.

Track B는 사전 선택과 실제 Native 배치 실행을 검증했다. 튜닝 P/DV와 Agg 사이에는 throughput과 latency tail의 절충이 있었다. K와 acceptance가 round 동작을 바꾸는 현상도 실측했다. 그러나 이 입력을 따로 모델링한 M2는 강한 aggregate M1보다 더 좋은 배치를 선택하지 못했다. 현재 M2를 논문의 핵심 성능 기여로 승격하지 않는다.

후속 연구에는 M1을 강한 비교 기준으로 유지한다. 우선 streaming tail과 적격 기준 가까이의 예측을 검증한다. K와 acceptance가 집계 수요만으로 구분되지 않는 배치 순서를 **실제로** 바꾸는 조건이 반복될 때 round-aware 모델을 다시 평가한다.

## 재현과 보존

- [실행 방법](../sd_pdv_phase7/README.md) · [계측 및 SLO 계약](../sd_pdv_phase7/EVALUATION.md)
- [선택 lock](../sd_pdv_phase7/artifacts/selection_lock.json) · [후보 registry](../sd_pdv_phase7/artifacts/candidate_registry.json) · [원문 단위 split](../sd_pdv_phase7/artifacts/split_manifest.json)
- [통신 crossover CSV](../sd_pdv_phase7/artifacts/communication_crossover.csv) · [요청별 accounting](../sd_pdv_phase7/artifacts/communication_requests.csv) · [같은 shape 물리 구간](../sd_pdv_phase7/artifacts/physical_edge_pairs.csv)
- [Online 결과 CSV](../sd_pdv_phase7/artifacts/online_layouts.csv) · [비교군별 matched 결과](../sd_pdv_phase7/artifacts/paired_policy_results.csv) · [SLO sensitivity](../sd_pdv_phase7/artifacts/slo_sensitivity.csv)
- [통신 crossover PDF](../sd_pdv_phase7/artifacts/figures/03_communication_crossover.pdf) · [지속 서빙 PDF](../sd_pdv_phase7/artifacts/figures/11_sustained_serving.pdf) · [15개 Figure의 PNG/PDF와 HTML](../sd_pdv_phase7/artifacts/figures/)

Raw archive는 `/home/esjung/external/sd-pdv-phase7-20261212`다. [등록한 명령](../sd_pdv_phase7/artifacts/registered_plans.json), [실행 기록](../sd_pdv_phase7/artifacts/executed_invocations.jsonl), [raw SHA-256](../sd_pdv_phase7/artifacts/raw_receipts_sha256.tsv), [추가 증거 SHA-256](../sd_pdv_phase7/artifacts/phase7_evidence_sha256.tsv)을 함께 보존했다. 모델 cache와 원문·토큰 payload는 Git에 포함하지 않았다.

선택 lock은 2026-12-12 06:37:32 KST에 닫았다. SHA-256은 `f5db91c1426e469978590bf68a028a07ccd1e31a1aa43c00e9543e83873a69c1`이다. 중단 복구와 확장에서 동일한 lock을 사용했다. 재실행 이후에는 `evaluation`과 사후 `offline_oracle`만 갱신했다.

캠페인 시작(03:43:07 KST)부터 마지막 GPU 실험 종료(11:00:24 KST)까지 7시간 17분이었다. 실험 예약에서 사용한 총량은 51.063 GPU-hours였다. Track A는 3.965, Track B는 47.098 GPU-hours였다. 예약 중 startup 및 warm-up을 포함한다. Burner 시간이나 physical kernel-active 시간과는 다른 지표다.

[GPU ledger](../sd_pdv_phase7/artifacts/gpu_reservations.csv)의 30개 scope 중 23개를 수집했다. 4개는 예약 전에 취소했고, 2개는 실행 서비스 재시작으로 중단됐고, 1개는 명령이 실패했다. 종료 상태를 기록한 invocation은 104개다. 103개가 성공했다. 중단 전 유효 결과는 보존했다. held-out 검증에 필요한 5개 중단 layout은 다시 실행했다. 최종 검수에서 미복구 receipt는 0개였다.

[전체 실행 집계](../sd_pdv_phase7/artifacts/campaign_counts.json)는 layout 시도 307개와 요약이 유효한 cohort 659개를 기록했다. 해당 cohort는 98,164/98,164건을 완료했다. 이 수에는 calibration, 정합성 검사, Clean/Profile/Clean 등이 포함된다. held-out 68,864건과 별도로 합산하지 않는다. Track A의 12개 물리 비교 중 3개는 same-shape 관문을 통과했다. 2개는 배치 shape가 다른 별도 요청 단위 증거다. 나머지 7개는 Diagnostic이다.

[보존 확인](../sd_pdv_phase7/artifacts/preservation_final.json)에서 원래 Checkout과 Phase VI의 HEAD 및 Git index SHA-256이 모두 같았다. TTS-PDV Method IV의 `a80c1bba119`, `resume_batch.json` 및 세 프로세스의 중지 상태도 그대로였다. Phase VII는 원래 Checkout 대신 `flashvep/sd-pdv-phase7-deployment-optimizer`에 보고서와 코드를 저장한다.

마지막 실험 후 승인된 `/home/esjung/vllm-ep/run_utilize.sh`를 GPU 0–7에 복원했다. [복원 확인](../sd_pdv_phase7/artifacts/burner_final.json)에서 8대 모두 새 token 생성 기록을 관측했다. 각 GPU의 첫 확인 시점 누적치는 32,768–65,536 tokens였다.
