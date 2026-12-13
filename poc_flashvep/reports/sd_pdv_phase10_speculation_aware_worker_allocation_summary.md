# SD-PDV Phase X: SLO-oriented speculation-aware worker allocation

## 요약

같은 P/DV 배분에서도 K를 바꾸면 실제로 streaming SLO 적격 여부가 달라졌다. 그러나 round-aware 모델 C8이 강한 aggregate 모델 C7보다 전반적으로 좋은 배치를 골랐다는 근거는 없다. 고정한 13개 조건에서 C8은 C7과 다른 worker 배분을 선택하지 않았다. 네 조건에서만 K가 달랐다. 그중 세 조건에서는 E2E safeguard를 넘었다.

5GPU 1K/512에서는 C8의 K7이 세 시작에서 TPOT p95를 9.18–12.36% 낮췄다. 두 반복에서 TTFT p95 회귀가 5% 기준을 넘었다. paired 평균 TPOT도 세 번 모두 높았다. 이는 재현된 지연 상충 관계다. 종합 Method 이득은 아니다.

3GPU EAGLE3의 지속 대조 두 번에서 같은 2P/1DV의 K3는 기본 K5보다 더 많은 SLO를 충족했다. 첫 대조는 1,189/1,280건 대 1,127/1,280건이었다. 두 번째는 1,217/1,280건 대 1,154/1,280건이었다. K3만 적격인 경우는 첫 시작에 한정됐다. C7과 C8은 사전에 적격 후보가 없다고 판단했다. 이 결과는 K 선택의 가치다. 두 정책의 성공적인 선택은 아니다.

초기 KV handoff와 반복 D/V 전환 경계의 적격 곡선을 2GPU에서 확보했다. 곡선은 단조 증가하지 않았다. 3GPU Natural EOS의 1.6 및 3.2 req/s에서도 반복 경계가 초기 KV handoff보다 컸다. 4.8와 6.4 req/s에는 적격 비교점이 없다. 경계 전체를 원격 통신 비용으로 해석하지 않는다.

## 연구 범위

이 실험은 TTFT보다 TPOT와 스트리밍 간격이 중요한 Interactive Serving을 대상으로 한다. Main Method는 Native P/DV를 고정한다. 같은 GPU 예산에서 Prefill worker 수, DV worker 수, speculation length K를 사전에 선택한다. Architecture 선택이나 scheduler 변경은 하지 않는다.

네 가지 질문을 별도로 평가한다. Track A는 부하와 물리 비용의 관계를 측정한다. Track B는 Agg와 P/DV의 TTFT·TPOT 상충 관계를 비교한다. Track C는 고정 K, 순차 최적화, Joint Aggregate C7, round-aware C8을 실제 Serving에서 비교한다. Track D는 외부 공식 경로와 두 가지 순수 TP 계열을 평가한다.

## 공통 실행 조건

Target은 Qwen3-8B다. DFlash K7/K15와 EAGLE3 K3/K5/K7을 사용한다. Native 경로는 BF16, vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1을 사용한다. CUDA Graph와 Chunked Prefill을 켠다. APC를 끈다. 모든 공통 플랫폼 arm은 `max_num_batched_tokens=8192`를 사용한다.

H100 SXM 80GB 8대의 한 호스트에서 실행했다. GPU 사이 연결의 토폴로지 표기는 NV18이다. 모델 revision은 Target `b968826d9c46dd6066d109eabc6255188de91218`, DFlash `9b41424b7109f9c5413454f481b09a82b85333f4`, EAGLE3 `9629dfce7a4a10564dd48d3e5485c3976095653c`다. 외부 공식 경로의 모델과 정밀도는 이 공통 플랫폼과 다를 수 있다.

Primary SLO는 TTFT ≤2 s, TPOT ≤10 ms/token, 요청별 positive burst-gap p95 ≤100 ms다. E2E 기준은 5 s + 허용 출력 길이 ×33 ms다. 정상 종료와 전체 요청의 90% 이상 충족을 요구한다. Goodput의 분모는 첫 예정 도착부터 마지막 완료까지의 시간이다. 미완료나 실패 요청은 attainment 분모에서 제외하지 않는다.

혼합 workload의 사전 등록된 TTFT 상한은 5 s다. 다른 Primary SLO 항목은 같다. 혼합 결과를 TTFT 2 s인 다른 조건과 한 기준의 적격성으로 합치지 않는다.

5% 이내 goodput 차이는 배치 선택에서 근접값으로 취급한다. 적격 배치 중 이 범위에 들어온 후보는 TPOT, TTFT 순서로 비교한다. TTFT p95, E2E p95, token throughput에는 각각 5%의 회귀 기준을 적용한다. 기준선이 부적격인 경우에도 원래 지표와 분모를 그대로 보고한다.

Batch-invariant Greedy에서는 같은 Target TP의 AR과 전체 토큰열을 비교한다. Native TP1의 일반 Serving과 물리 프로파일은 다른 실행이다. 물리값은 Clean/Profile/Clean, 출력과 클럭, 기록 범위를 모두 확인한다. 5% 관문을 넘은 프로파일을 적격 비용 곡선에 넣지 않는다.

## 비용 및 근거 구분

`Initial exposed KV handoff`는 P/DV에서 관측한 초기 의존 시간이다. `Non-compute D/V transition boundary`는 PV/D에서 물리 실행 사이에 남은 반복 경계다. 이 경계 전체가 원격 전송이나 분리로 추가된 시간은 아니다. 원격 전용 작업, Local–Remote 전환 차이, 공통 GPU 연산을 따로 기록한다.

Phase VIII의 DFlash K15, 2GPU, 1K/1024 held-out에서 평균 KV handoff는 63.123 ms였다. 평균 반복 경계는 491.894 ms였다. 평균 비용의 비율은 7.793배였다(95% CI [7.316, 8.287]). 이 비교에서 확인한 원격 전용 작업은 양의 generation 차이 합의 13.25%였다. 반대로 32K/64에서 반복 경계/KV 비율은 0.406배였다. 이 수치는 Phase X의 새 측정값이 아니다.

Phase VI의 3GPU 2PV/1D, 1K/512, 3.2 req/s에서 DFlash의 Target 두 GPU는 각각 61.7%와 60.9%가 kernel-active였다. Draft는 20.1%였다. EAGLE3는 각각 57.0%, 57.0%, 29.8%였다. Target 중 하나 이상이 active일 때 Draft가 kernel-idle인 비중은 각각 82.7%와 71.2%였다. 이는 TP1 Target 복제본의 관측이다. 이 값을 TP rank나 외부 시스템에 적용하지 않는다.

같은 [Phase VI 고정 부하 대조](sd_pdv_phase6_causal_motivation_and_dv_locality_summary.md)에서 DFlash K15, 1K/512, 5.0 req/s의 Draft kernel-active는 4/5/6GPU에서 29.41%, 42.39%, 50.19%였다. 각 배치는 160개 prompt와 같은 도착 기록을 사용했다. Target GPU 수와 물리 GPU 집합이 함께 바뀌었다. 이 결과는 전용 Draft가 항상 거의 유휴라는 해석을 뒷받침하지 않는다.

## 선택과 평가 절차

C7과 C8은 같은 History A/B/C와 같은 적격 후보 집합을 사용한다. C7은 aggregate P·DV 용량 및 수요를 사용한다. C8은 과거 요청의 진행량, 관측 라운드 간격, 스트리밍 꼬리의 공동 분포를 반영한다. 라운드 간격은 사용자에게 노출된 관측 시간이다. 이를 GPU compute로 해석하지 않는다.

선택 전에 원문 ID와 prompt hash로 평가 은행을 분리한다. 선택 파일은 은행, 명령, 학습 자료, 소스 및 정합성 검사 해시를 기록한다. 이후 다른 구성을 선택해 같은 Method 결과라고 부르지 않는다. 여러 정책이 같은 후보를 선택하면 등록한 각 시작마다 같은 물리 실행을 공유한다. 이는 독립적인 성능 차이의 근거가 아니다.

초기 필터링으로 History A 40개 cohort(1,360 offered requests), B 794개(142,744건), C 198개(13,952건)를 유지했다. 3/4/5GPU DFlash의 선택 시점에는 새 개발 자료를 더해 History A가 각각 99/170/135개 cohort였다. B와 C의 스냅샷 개수는 같았다. History별 비교는 같은 표본 예산 대조와 사용 가능한 전체 기록 대조를 구분한다.

Oracle은 실제로 관측한 적격 후보 중 최고값을 사후 선택한다. 미측정 후보에 대한 상한을 의미하지 않는다. 정식 Method 결과와 Oracle을 분리한다. C7과 C8이 다른 경우 같은 요청을 대조한다. 문서 단위 95% bootstrap과 독립 서버 시작 간 변동을 구분한다.

## Track A: 부하별 KV handoff와 D/V 전환 경계

2GPU, DFlash K15, 입력 8K, 출력 512에서 같은 prompt bank와 Constant 도착 패턴을 사용했다. 이 표의 평균은 물리 창에서 두 경계를 매칭할 수 있었던 요청을 기준으로 한다. 0.20 req/s의 이전 재측정만 전체 실행이 N64다. 다른 실행은 N48이다.

| Offered QPS (req/s) | Phase | Matched requests | Mean KV handoff (ms) | Mean D/V boundary (ms) |
|---:|---|---:|---:|---:|
| 0.20 | VIII | 9 | 111.731 | 520.368 |
| 0.40 | X | 22 | 137.939 | 504.964 |
| 0.60 | VIII | 22 | 164.930 | 371.435 |
| 0.70 | VIII | 24 | 121.495 | 390.154 |
| 0.80 | VIII | 24 | 132.113 | 475.039 |
| 0.85 | X | 24 | 141.149 | 470.526 |
| 1.00 | X | 24 | 124.364 | 356.285 |

0.40 req/s의 비용 비율은 3.661배였다(95% CI [3.193, 4.284]). 0.85 req/s는 3.334배였다(95% CI [2.942, 3.819]). 1.00 req/s는 2.865배였다(95% CI [2.511, 3.281]). KV 비용과 D/V 전환 경계는 모두 단조 증가하지 않았다. 0.60→0.80 req/s에서 경계는 늘었다. 0.80→1.00 req/s에서는 다시 줄었다.

0.80, 0.85, 1.00 req/s의 평균 보고 round 수는 모두 134.208회였다. 관측 cycle당 경계는 각각 3.839 ms, 3.806 ms, 2.923 ms였다. 이 구간의 누적 경계 차이는 round 수 증가로 설명되지 않는다. 관측 cycle 수와 엔진 round 수는 같은 지표가 아니다.

적격 창 7개에서 PV/D의 Target GPU는 62.1–77.2%, Draft GPU는 9.4–11.8%가 kernel-active였다. 0.85 req/s에서는 각각 73.2%와 9.6%였다. 이는 관측 창의 TP1 결과다. 전체 실행의 GPU 이용률, TP 기반 prior work의 측정값, 또는 전송 장치의 유휴 비율은 아니다.

0.85 req/s의 첫 실행은 전체 토큰열 대조를 48/48건 통과했다. 그러나 P/DV의 Clean-to-Clean TTFT p95가 6.92% 변했다. 첫 실행은 Diagnostic이다. 표에는 독립 서버에서 다시 실행한 적격값을 넣었다. 0.40 req/s의 물리 표본 22건만 다시 대조한 추가 점검에서는 세 지연 p95의 최대 계측 변화가 3.78%였다. 표본은 물리 경계가 복원된 요청으로 선택했으므로 이 점검은 별도 적격 판정이 아니다.

3GPU LongBench의 6.4 req/s에서 24초 CUPTI 창을 등록했다. 관측 창을 켜기 전 Clean의 2P/1DV는 1,280/1,280건을 완료했다. 일반 참고 SLO는 1,259/1,280건이 충족했다. 그다음 Profile에서는 DV EngineCore가 `NIXL_ERR_BACKEND`와 CUDA launch failure를 기록하고 종료했다. 이 실행의 물리값은 `HOLD_MEASUREMENT`다. 첫 Clean은 Batch-invariant 프로파일 대조로 보존한다. 정상 Serving의 Throughput 결과나 적격 D/V 비용으로 대신하지 않는다.

3.2 req/s에서 양쪽 출력은 176/176건 일치했고 64건의 물리 경계를 매칭했다. P/DV의 Profile TPOT p95가 두 Clean 평균보다 5.88% 증가해 비용 대조는 Diagnostic으로 분류했다. 4.8 req/s에서는 224/224건이 일치했고 78건을 매칭했다. P/DV의 Profile TPOT p95는 20.97%, E2E p95는 21.96% 증가했다. PV/D의 계측 통과만으로 두 배치의 비용 비율을 적격값으로 만들 수 없다.

3.2 req/s의 12초 창 재시도에서도 전체 출력은 176/176건 일치했다. 23건의 요청과 같은 shape의 cycle 113회를 매칭했다. P/DV의 Profile E2E p95 변화는 3.78%였다. 그러나 두 Clean의 E2E p95 차이는 5.29%였다. 이 재시도도 Diagnostic이다.

1.6 req/s에서는 출력 112/112건이 일치했다. 적격 창의 매칭 표본은 서로 다른 원문 35건이다. 평균 KV handoff는 117.207 ms였다(95% CI [99.358, 135.399]). 평균 D/V 전환 경계는 289.457 ms였다(95% CI [207.756, 374.743]). 평균 비용의 비율은 2.470배였다(95% CI [1.699, 3.442]). 관측 cycle은 2,097회다. 이 중 같은 shape로 대조한 cycle은 463회다. 이 한 점은 Natural EOS에서 반복 경계가 KV handoff보다 큰 예다. 고부하에서 경계가 다시 증가한다는 근거는 아니다.

3.2 req/s의 마지막 독립 Clean/Profile/Clean은 기존 물리 관문을 통과했다. 두 배치와 Target AR의 전체 출력 대조는 176/176건이었다. 서로 다른 원문 23건을 물리적으로 매칭했다. 평균 KV handoff는 111.642 ms였다(95% CI [94.822, 129.902]). 평균 반복 경계는 204.649 ms였다(95% CI [150.466, 263.343]). 평균 비용의 비율은 1.833배였다(95% CI [1.304, 2.486]). 관측 cycle은 939회였다. 이 중 110회를 같은 shape로 대조했다.

3.2 req/s의 P/DV Profile E2E p95 변화는 4.994%였다. 기존 물리 관문은 TTFT·TPOT·E2E p95와 token throughput을 기준으로 한다. 별도의 요청별 burst-gap p95의 p95 진단에서는 Profile 변화가 +21.10%, Clean 간 차이가 5.15%였다. 따라서 이 계측은 물리 경계에만 사용한다. 스트리밍 꼬리의 원인 분해 근거로 쓰지 않는다.

1.6→3.2 req/s에서 물리 표본의 평균 보고 round 수는 62.514회에서 47.478회로 낮았다. 관측 cycle당 경계 평균은 4.831 ms에서 5.013 ms로 높았다. 누적 경계 평균은 낮아졌다. 두 계측의 요청 표본과 물리 관측 구간은 다르다. 이 비교는 round 수와 회당 비용의 관측 차이를 보여준다. QPS만의 인과 효과는 아니다.

각 부하의 첫 Clean에서 PV/D의 일반 SLO 충족은 1.6/3.2/4.8 req/s 순서로 110/112건, 130/176건, 78/224건이었다. 같은 P/DV 실행은 각각 112/112건, 176/176건, 224/224건이었다. 두 배치 모두 이 세 부하에서 단기 queue 관문을 통과했다. 따라서 3.2와 4.8 req/s의 PV/D를 SLO 부적격으로 분류하되 장기 포화로 단정하지 않는다.

## Track B: TTFT–TPOT 상충 관계

고정 균등 배분 비교는 46개다. 이 중 30개는 Phase X에서 새로 실행했다. 16개는 같은 8192 조건의 이전 실행이다. 3/4/5/6/8GPU 표본은 각각 25/11/8/1/1개다. p95 차이 5% 이내를 practical tie로 분류했다. 이 빈도는 평가한 시나리오의 개수다. 전체 서비스 분포에 대한 추정은 아니다.

| Latency outcome | Matched scenarios |
|---|---:|
| Agg lower TTFT and P/DV lower TPOT | 33/46 (71.74%) |
| Agg lower TTFT, TPOT tie | 10/46 |
| Agg lower TTFT and TPOT | 2/46 |
| P/DV lower TTFT and TPOT | 1/46 |
| P/DV lower TTFT and Agg lower TPOT | 0/46 |

일반적인 상충 관계는 DFlash에서 27/35개, EAGLE3에서 6/11개에 나타났다. 두 배치가 모두 단기 queue 관문을 통과한 조건에서는 18/24개가 이 유형이었다. 나머지 6개는 TTFT가 Agg에서 낮았고 TPOT는 practical tie였다. 단기 queue 관문은 지속 처리 능력을 보장하지 않는다.

DFlash 1K/512의 3GPU, 12 req/s에서는 P/DV의 TTFT와 TPOT가 모두 낮았다. 같은 길이의 4GPU 16 req/s 및 5GPU 17 req/s에서는 Agg가 두 지표 모두 앞섰다. 과거 개발 자료로 고른 P/DV 배분 30개를 별도로 비교했다. 이 비교에서는 일반적인 상충 관계가 15/30개, Agg가 두 지표에서 앞서는 경우가 10/30개였다. 균등 배분과 튜닝한 배분의 결과를 같은 빈도로 합치지 않는다.

오프라인 TPOT 중심 기준(TTFT 5 s, TPOT 10 ms/token, gap 100 ms)에서 P/DV는 44/46개, Agg는 39/46개가 적격이었다. 적격 goodput은 P/DV 우위 6개, Agg 우위 3개, 5% 이내 동률 35개, 모두 부적격 2개였다. 단기 queue 관문을 모두 통과한 24개에서는 P/DV 우위가 2개, 동률이 22개였다. TTFT를 0.5 s로 제한한 별도 정책에서는 Agg가 17/46개에서 우위였다. 이 차이는 오프라인 SLO 적용 결과다. 배치를 새로 실행해 얻은 개선은 아니다.

따라서 P/DV 고정은 TPOT 중심 서비스에 맞춘 합리적인 실험 범위다. Agg를 제외해도 모든 workload에서 손실이 없다는 뜻은 아니다.

## Track C: 공동 최적화의 개발 여지

Primary SLO에서 전체 ratio × K 조합을 측정하고 적격 후보를 확보한 개발 시나리오는 22개다. 이 중 4개에서 K별 적격 최적 배분이 달랐다. 예를 들어 5GPU DFlash LongBench 10.5 req/s에서 K15의 최적값은 3P/2DV였다. K7의 최적값은 2P/3DV였다. 두 K를 함께 탐색한 Oracle은 3P/2DV K15였다.

고정 기본 K Oracle 대비 최대 goodput 차이는 8.66%였다. 3GPU EAGLE3, LongBench 7.2 req/s의 개발 실행이다. K-first 대조가 적격인 19개 조건의 최대 차이는 2.88%였다. Allocation-first는 22개 모두에서 Joint Oracle과 같은 goodput을 확보했다. 이는 측정된 개발 후보를 사후 선택한 결과다. 같은 개선을 새 요청에서 자동으로 얻는다는 의미는 아니다.

## Track C: 3GPU DFlash held-out

세 조건, 총 20개의 등록된 실행을 완료했다. C7과 C8은 세 조건에서 같은 K와 worker 배분을 선택했다. 두 정책의 같은 선택은 같은 실행을 사용한다.

| LongBench condition | Configuration | SLO requests | Goodput (req/s) | TPOT p95 (ms/token) |
|---|---|---:|---:|---:|
| 6.4 req/s, N128 ×3 | C3, 2P/1DV K15 | 374/384 | 5.054 | 8.464 |
| 6.4 req/s, N128 ×3 | C7 = C8, 2P/1DV K7 | 370/384 | 5.017 | 9.531 |
| 8.0 req/s, N128 | C3, 2P/1DV K15 | 116/128 | 6.292 | 10.519 |
| 8.0 req/s, N128 | C7 = C8, 2P/1DV K7 | 108/128 | 5.854 | 11.771 |
| 6.4 req/s, N1280 | C3 = C7 = C8, 2P/1DV K15 | 1146/1280 | 5.627 | 11.247 |

N128 ×3의 goodput과 TPOT는 독립 시작별 통계의 중앙값이다. SLO 충족 건수는 세 시작의 합이다. 8.0 req/s는 한 번의 시작이다. 이 조건에서는 고정 K인 C3만 위 정책 대조에서 90%를 충족했다.

지속 실행의 도착 구간은 200.256초였다. 2P/1DV에서 K=7은 1,098/1,280건, 5.385 req/s였다. 1P/2DV에서는 K=7과 K=15가 각각 165/1,280건을 충족했다. 네 조합 모두 90%에 미달했다. C7과 C8은 시행 전에 이 조건을 부적격으로 예측했다. 표의 2P/1DV K15는 두 정책의 best effort다.

따라서 이 3GPU DFlash 범위에서는 C8의 추가 이득이 없다. 이 결과만으로 다른 알고리즘이나 GPU 수의 결과를 대신하지 않는다.

## Track C: 4GPU DFlash 첫 반복 대조

LongBench 8.0 req/s의 독립 N128 시작 세 번에서 C3, C7, C8은 모두 2P/2DV를 선택했다. C3는 고정 K15다. C7과 C8은 K7을 선택했다. 두 구성 모두 각 시작에서 90% SLO를 충족했다.

| Frozen choice | SLO requests | Median goodput (req/s) | Median TPOT p95 (ms/token) | Median E2E p95 (ms) |
|---|---:|---:|---:|---:|
| C3: K15 | 383/384 | 7.137 | 7.332 | 2,911.311 |
| C7 = C8: K7 | 378/384 | 6.982 | 8.026 | 3,145.919 |

이 조건에서 K7의 추가 탐색은 고정 K15보다 goodput이나 TPOT를 개선하지 못했다. C7과 C8은 같은 물리 실행을 공유했다.

9.5 req/s의 LongBench 한 시작에서도 두 정책은 2P/2DV K7을 골랐다. K7은 126/128건과 7.918 req/s, 고정 K15는 127/128건과 8.168 req/s였다. TPOT p95는 각각 8.513과 7.413 ms/token이었다.

반대로 1K/512, 16 req/s에서는 두 정책이 1P/3DV K7을 골랐다. K7과 같은 배분의 K15는 모두 128/128건을 충족했다. K7은 12.704 req/s였다. K15는 12.557 req/s였다. TPOT p95는 각각 4.336과 4.895 ms/token이었다. E2E p95는 각각 2,372.706과 2,658.608 ms였다. 이 단일 시작에서 K7의 TPOT p95는 11.4% 낮았다. 이는 K 선택이 유용한 사례다. C7도 같은 K를 선택했으므로 round-aware 모델 고유의 이득이 아니다.

같은 요청을 짝지으면 K7−K15의 평균 TPOT 차이는 +0.296 ms/token이었다(48개 원문, 95% CI [0.222, 0.368]). 평균 E2E 차이는 +137.965 ms였다(95% CI [100.586, 174.436]). 따라서 이 시작에서 낮은 p95는 평균 지연 개선을 의미하지 않는다.

새 도착 seed로 두 번 더 반복했다. 두 반복에서 각 arm은 128/128건을 충족했다. TPOT p95는 첫 반복에서 K7 4.401 대 K15 4.853 ms/token이었다. 둘째 반복에서는 4.503 대 4.689 ms/token이었다. E2E p95도 K7이 두 번 모두 낮았다. 반면 paired 평균 TPOT 차이는 각각 +0.271 ms/token(95% CI [0.190, 0.349])과 +0.300 ms/token(95% CI [0.226, 0.375])이었다. 꼬리 지연과 평균 지연의 반대 방향이 재현됐다.

4GPU의 등록된 30개 실행을 모두 마쳤다. 1K/512의 K7은 측정 후보 Oracle과 일치했다. 두 LongBench 조건의 K7은 각각 Oracle보다 goodput이 2.17%와 3.06% 낮았다. 두 값은 5% 근접 범위다.

## Track C: 3GPU EAGLE3

LongBench 7.2 req/s에서 두 worker 배분과 K3/K5/K7을 독립 N128 시작 세 번씩 실행했다. 2P/1DV의 K3/K5/K7은 합계 332/384건, 312/384건, 286/384건을 각각 충족했다. 1P/2DV는 어느 K에서도 한 시작에 46건을 넘지 못했다. 여섯 조합 중 모든 시작에서 적격인 후보는 없었다.

C7과 C8은 모두 2P/1DV K3를 선택했다. 예상 attainment는 각각 93.32%와 96.01%였다. 실제 K3의 세 시작은 103/128건, 116/128건, 113/128건을 충족했다. 이 조건에서 두 모델은 모두 feasibility를 과대 예측했다. 개발 Oracle에서 관측한 이득은 held-out의 90%를 보장하지 않았다.

5.6 req/s의 지속 대조에서는 두 모델 다 사전에 적격 구성이 없다고 판단했다. 그러나 2P/1DV K3가 1,189/1,280건(92.89%)과 5.360 req/s를 기록했다. 도착 구간은 219.037초였다. 같은 K의 1P/2DV는 236/1,280건을 충족했다. 2P/1DV K3는 이미 고정한 비교 후보의 결과다. 사후에 Method의 선택으로 바꾸지 않는다.

같은 지속 도착 기록과 2P/1DV 배분에서 K5는 1,127/1,280건(88.05%)과 5.079 req/s였다. C7과 C8의 best effort인 K7은 1,091/1,280건(85.23%)과 4.914 req/s였다. 세 K의 TPOT p95는 K3, K5, K7 순서로 각각 10.353, 10.989, 11.246 ms/token이었다. K3는 적격이고 K5와 K7은 부적격인 사례다. 이 비교에서 바뀐 후보 변수는 K다. 적격인 K를 사전에 고르는 Method의 성공은 아니다. 지속 Oracle은 실제 실행한 5개 후보로 제한한다.

K3−K5의 paired attainment 차이는 +4.84%p였다(48개 원문, 95% CI [2.97, 7.01]%p). 평균 TPOT 차이는 −0.320 ms/token이었다(95% CI [−0.446, −0.205]). 평균 E2E 차이는 −94.102 ms였다(95% CI [−125.151, −66.249]). 이 구간은 원문 간 차이를 반영한다. 서버 간 반복 오차는 별도로 평가한다.

같은 held-out 원문 은행에 새 도착 seed를 적용하고 서버를 독립적으로 다시 시작했다. 두 arm에서 230.053초의 같은 도착 기록을 사용했다. 두 번째 대조의 K3는 1,217/1,280건과 5.220 req/s였다. K5는 1,154/1,280건과 4.951 req/s였다. TPOT p95는 각각 9.978과 10.789 ms/token이었다. E2E p95는 각각 4,465.613과 4,737.047 ms였다. 두 구성 모두 이 반복에서 SLO와 queue 관문을 통과했다.

두 번째 대조의 paired attainment 차이는 +4.92%p였다(48개 원문, 95% CI [3.04, 7.02]%p). 평균 TPOT 차이는 −0.427 ms/token이었다(95% CI [−0.523, −0.325]). 평균 E2E 차이는 −145.300 ms였다(95% CI [−235.645, −80.671]). 따라서 K3의 지연과 충족률 개선 방향은 유지됐다. K5가 90%에 미달하는 현상은 재현되지 않았다. 새로운 원문 분포에서의 일반화는 미측정이다.

1K/512의 10 req/s에서는 C7과 C8이 1P/2DV K3를 골랐다. 같은 배분의 K3와 K5는 각각 128/128건을 충족했다. Goodput은 각각 9.701과 9.610 req/s였다. TPOT p95는 5.639와 6.157 ms/token이었다. K3는 실제 후보 Oracle과 같았다. 이 조건은 한 시작이며, C7과 C8은 같은 결과를 공유한다.

## Track C: 5GPU DFlash

LongBench 10.5 req/s에서는 C7과 C8이 다르게 선택했다. Worker Allocation은 두 정책 모두 2P/3DV였다. C7은 K15를 골랐다. C8은 K7을 골랐다.

| Frozen choice | SLO requests | Median goodput (req/s) | Median TPOT p95 (ms/token) | Median E2E p95 (ms) |
|---|---:|---:|---:|---:|
| C7: K15 | 380/384 | 8.143 | 6.055 | 3,012.573 |
| C8: K7 | 382/384 | 8.055 | 6.403 | 3,262.550 |

두 구성 모두 독립 N128 시작 세 번에서 적격이었다. C8은 C7보다 더 많은 요청을 충족했지만 종료까지의 시간이 길었다. Goodput의 중앙값은 1.07% 낮았다. TPOT p95는 5.74%, E2E p95는 8.30% 높았다. E2E의 5% safeguard를 넘었다. 이 실행은 C8의 추가 이득을 지지하지 않는다.

같은 부하의 지속 N2048 대조에서는 두 정책 다 사전에 적격 구성이 없다고 반환했다. C7의 best effort는 3P/2DV K15였다. C8의 best effort는 3P/2DV K7이었다. 실제 도착 구간은 194.583초다.

| Sustained arm | SLO requests | Goodput (req/s) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---:|---:|---:|---:|
| C7 best effort: 3P/2DV K15 | 1,982/2,048 | 10.103 | 9.196 | 3,494.547 |
| C8 best effort: 3P/2DV K7 | 1,932/2,048 | 9.833 | 10.005 | 3,856.235 |
| Matched reference: 2P/3DV K15 | 1,822/2,048 | 9.273 | 6.815 | 3,853.321 |

3P/2DV 두 구성은 실제로 적격이었다. 두 정책은 이 가능성을 과소 예측했다. C8은 C7보다 goodput이 2.67% 낮았다. TPOT p95는 8.80%, E2E p95는 10.35% 높았다. 동일한 K15에서도 2P/3DV는 적격이 아니었다. 이 대조는 지속 부하에서 배분의 중요성을 보여준다. 추가 round-aware 모델의 이득은 지지하지 않는다.

1K/512, 17 req/s에서는 C7과 C8이 모두 1P/4DV를 선택했다. C7은 K15였다. C8은 K7이었다. 첫 시작에서 둘 다 128/128건을 충족했다. Goodput은 C7 14.019 req/s, C8 14.179 req/s였다. TPOT p95는 각각 4.799와 4.339 ms/token이었다. E2E p95는 각각 2,585.273과 2,358.089 ms였다. C8의 TPOT p95는 9.58% 낮았다. LongBench에서는 방향이 반대였다.

그러나 같은 요청을 짝지은 평균은 K7에서 더 높았다. TPOT 차이는 +0.258 ms/token이었다(48개 원문, 95% CI [0.165, 0.340]). E2E 차이는 +130.535 ms였다(95% CI [82.764, 172.532]). 이 조건의 초기 이득은 전체 요청의 지연 감소가 아니라 p95의 개선이다.

두 번의 독립 반복에서 각 arm은 128/128건을 충족했다. K7과 K15의 TPOT p95는 첫 반복에서 4.327 대 4.937 ms/token, 둘째에서 4.305 대 4.741 ms/token이었다. K7의 E2E p95도 두 번 모두 낮았다. Goodput 이득은 세 시작에서 0.94–1.23%였다.

두 반복에서 K7의 TTFT p95는 각각 6.90%, 33.35% 높았다. 둘 다 5% safeguard를 넘었다. paired 평균 TPOT는 K7이 각각 +0.264 ms/token(95% CI [0.200, 0.323])과 +0.273 ms/token(95% CI [0.207, 0.330]) 높았다. 이 반복은 같은 원문 은행에서 꼬리 지연 개선을 확인한다. 모든 지연 지표가 좋아졌거나 사전 기준을 만족한 것은 아니다.

## Track C: 혼합 workload 및 전체 선택 결과

혼합 workload는 1K/1024와 16K/128 요청으로 구성했다. 3GPU, DFlash, 2.4 req/s의 bursty 도착에서 독립 N128 시작을 세 번 사용했다. C7과 C8은 같은 1P/2DV를 골랐다. C7은 K15, C8은 K7이었다. 두 구성 모두 384/384건을 충족했다. 시작별 goodput의 중앙값은 각각 2.624와 2.599 req/s였다. TPOT p95 중앙값은 각각 7.884와 8.674 ms/token이었다. E2E p95 중앙값은 각각 3,946.984와 4,367.241 ms였다. C8의 E2E 증가율은 10.65%였다.

고정한 핵심 실행 126개를 모두 완료했다. 13개 조건 중 9개에서 C7과 C8은 같은 구성을 사용했다. 선택이 다른 네 조건 중 하나에서 C8의 지연이 줄었다. 나머지 세 조건은 E2E safeguard를 넘었다. 이 집계는 workload별로 고정한 SLO를 적용한다.

실제 적격 선택은 균등 배분 C0가 8/13개, 고정 K의 M1 C3가 10/13개였다. K-first C5는 10/13개였다. Allocation-first C6, Joint Aggregate C7, C8은 각각 9/13개였다. C7과 C8이 선택한 후보의 측정 Oracle 대비 regret 중앙값은 각각 1.12%와 2.17%였다. Regret은 적격 구성과 측정 Oracle이 있는 조건에서만 계산했다.

Held-out에서도 C7과 C6가 고른 구성이 13/13개에서 같았다. 두 정책은 같은 집합의 측정 실행을 공유했다. K 선택에 가치가 있다는 근거는 있지만, 배분과 K를 함께 탐색하는 방식이 이 순차 대조를 넘어섰다는 근거는 없다.

평균 수요를 쓰는 C1, workload-only C2, 고정 K의 M2 C4도 각각 10/13개에서 적격이었다. 적격 측정 Oracle이 있는 11개 조건에서 C7과 C8의 배분 일치는 각각 9/11개였다. K 일치는 각각 5/11개와 3/11개였다. 배분과 K를 모두 맞춘 경우는 각각 4/11개와 3/11개였다.

Acceptance 분포를 제거해도 C8의 13개 선택은 바뀌지 않았다. 라운드 진행량 분포를 제거하면 6개 선택이 바뀌었다. 이 제거 대조도 9/13개에서 적격이었고 regret 중앙값은 1.12%였다. Streaming-tail 모형을 제거하면 C7과 같은 선택을 했다. K를 고정하면 10/13개에서 적격이었다. 따라서 기능이 선택을 바꿨다는 사실만으로 추가 이득을 주장할 수 없다.

같은 개수의 historical cohort를 사용했을 때 History A/B/C의 실제 적격 선택은 각각 8/13, 9/13, 8/13개였다. 전체 사용 가능 기록을 사용한 때도 개수는 같았다. 이 실험에서는 B가 가장 많은 조건에서 적격이었다. 데이터 수집 비용과 workload 구성이 다르므로 일반적인 History 품질 순위로 해석하지 않는다.

C8의 후보별 TPOT p95 예측 MAE는 0.997 ms/token이었다. C7은 1.083 ms/token이었다. 반대로 joint attainment MAE는 C8 12.29%p, C7 12.22%p였다. 관측이 완결된 70개 후보에서 feasibility precision은 C8 34/43(79.1%), C7 34/41(82.9%)이었다. Recall은 두 모델 모두 34/39(87.2%)였다. 최종 선택의 feasibility는 두 모델이 모두 10개 조건에서 예측했고, 그중 각각 2개가 실제로 부적격이었다. 일부 예측 오차 감소가 더 나은 배치 선택으로 이어지지 않았다.

13개 조건의 추론과 내부 정책 대조에 0.143–1.623초가 걸렸다. 중앙값은 0.228초였다. 126개 Native 서버 시작의 준비 시간은 42.26–122.42초였다. 중앙값은 114.915초였다. 선택 알고리즘의 CPU 응답 시간에는 서버 준비나 historical trace 수집이 포함되지 않는다.

### 실제 Speculative progress

5GPU DFlash 1K/512, 1P/4DV의 초기 대조에서는 K7의 acceptance가 40.16%였다. K15는 22.79%였다. 보고 round당 출력은 각각 3.791개와 4.373개였다. 각 arm의 round counter는 128/128건을 포함한다. 5GPU LongBench 지속 대조의 3P/2DV에서도 K7의 acceptance는 26.91%로 K15의 15.66%보다 높았다. 보고 round당 출력은 K7 2.863개, K15 3.317개였다. 각 arm에서 2,048/2,048건을 관측했다.

3GPU 지속 EAGLE3의 2P/1DV도 같은 방향을 보였다. K3/K5/K7의 acceptance는 각각 33.28%, 21.73%, 15.76%였다. 보고 round당 출력은 1.997개, 2.083개, 2.099개였다. 각 arm의 counter는 1,280/1,280건이다. 이 지표는 출력 토큰 합을 보고 round 수로 나눈 값이다. 첫 토큰을 제외한 변형도 CSV에 보존한다. Acceptance가 높다는 사실만으로 확정 진행량이나 TPOT가 개선됐다고 판정할 수 없다.

## Track D: 공식 경로의 실행 범위

- [MineDraft](https://proceedings.mlr.press/v306/tang26w.html)는 Target TP2와 별도 Draft를 구성했다. 첫 Graph 시작은 KV 할당 중 OOM으로 실패했다. 4,096 KV 블록을 사용한 Graph 재실행은 캡처 후 진행이 없어 종료했다. Eager 실행은 64/64건을 완료했다. 같은 TP2의 Graph AR과는 20/64건, Eager AR과는 21/64건의 전체 출력이 일치했다. Eager 대조의 도착 구간은 43.345초다. 이 결과는 공식 경로의 scoped replay다. Native DFlash와의 적격 성능 비교가 아니다.
- MineDraft의 Eager AR과 Graph AR도 전체 토큰열은 26/64건만 일치했다. 이 두 AR의 첫 토큰은 64건 모두 일치했다. 같은 Eager 모드의 MineDraft와 AR은 3/64건에서 첫 토큰부터 달랐다. 이 비교로 Graph 모드 차이와 TETRIS의 인과적 기여를 분리할 수 없다.
- 독립 Eager AR을 하나 더 실행했다. Eager AR 두 시작끼리도 30/64건만 전체 토큰열이 일치했다. 같은 모드의 AR 반복성도 이 범위에서 확인되지 않았다.
- MineDraft의 별도 TETRIS 진단은 최대 동시 sequence 수를 32에서 4로 낮췄다. 병렬 경로의 선택 임계값은 16에서 2가 됐다. 이 실행은 24/24건을 완료했고 실제 TETRIS 선택 경로를 94회 확인했다. 진단 실행의 threshold와 batch 계약은 공식 대조와 다르다. 이 결과를 공식 기본 설정의 정합성이나 성능 근거로 사용하지 않는다.
- [StarSD](https://arxiv.org/abs/2601.21622)는 한 Draft 프로세스와 Target 두 개를 사용했다. 첫 실제 도착 대조는 96/96건을 완료했다. 같은 Target 커널을 쓰는 재시험은 128/128건을 완료했다. 도착 구간은 71.582초다. 같은 Target AR과의 전체 출력 일치는 첫 재시험에서 44/48건이었다. 공식 경로는 한 번에 한 client task를 처리한다. 여러 Target이 같은 Draft Forward에 병합됐다고 해석하지 않는다.
- StarSD의 Draft는 kernel-active 12.72%였다. 두 Target은 각각 20.89%와 20.87%였다. Nsight의 관측 창은 GPU마다 약 22.6–22.8초다. E2E p95는 첫 Clean 실행에서 4,066.600 ms, 계측 실행에서 32,250.894 ms였다. 이는 observer 관문에 실패한 Diagnostic이다. 이 비율을 TP 기반 시스템이나 장기 안정 상태에 외삽하지 않는다.
- [SwiftSpec](https://arxiv.org/abs/2506.11309)은 격리 환경에서 DeepSeek-Coder 6.7B Target과 1.3B Draft의 AWQ calibration을 완료했다. 초기 변환에서 사용하지 않는 모듈의 import 오류와 NCCL rank 장치 지정 오류를 각각 확인했다. 변환기의 장치 지정 순서를 바로잡은 뒤 Target TP2 shard 두 개와 Draft TP1 shard 한 개를 만들었다. 첫 추론 시도는 depth의 root width가 빠진 인자로 중단됐다.
- 공식 width 구성 규칙을 적용한 마지막 SwiftSpec 시도는 두 TP 그룹에서 모델을 로드했다. Draft rank의 CUDA Graph 캡처도 완료했다. 그 후 local rank 2가 SIGSEGV로 종료했다. 기록된 MT-Bench 답변이 없다. 독립 TP의 변환 및 시작 로그는 보존한다. 비동기 추론 재현과 성능은 `HOLD_ENVIRONMENT`다. 이 실패는 공통 플랫폼에서 SwiftSpec이 더 느리다는 증거가 아니다.
- [SPECTRE](https://arxiv.org/abs/2605.08151)는 [공개 PR](https://github.com/sgl-project/sglang/pull/22272)의 head를 사용했다. 두 GPU에서 Main 94/96건, Secondary 39/39건을 완료했다. 정상 완료 Main 요청에서 speculative verification 3,414회와 accepted draft token 7,334개를 기록했다. AR 전체 출력은 Main 47/96건과 Secondary 23/39건이 일치했다. 공식 원격 경로의 Serving 실행은 확보했지만 정합성은 보류한다.
- SPECTRE의 Main과 Secondary goodput은 각각 1.848, 0.827 req/s였다. 두 서비스를 동시에 실행한 AR은 각각 2.000, 0.847 req/s였다. 두 GPU를 모두 계산했다. 이 수치는 정합성을 통과하지 않은 공식 Runtime Diagnostic이다. 공통 플랫폼 순위에 넣지 않는다.

## Track D: 공통 플랫폼 TP 정합성

Agg TP2와 PV TP2+D는 DFlash K15 및 EAGLE3 K5에서 각각 같은 TP의 Target AR과 전체 토큰열이 일치했다. 1K/512와 Natural EOS 각각 48건이다. 두 독립 TP2 AR의 출력도 각 workload에서 48/48건 일치했다. 통과 지표는 Batch-invariant Greedy 정합성이다. 일반 Serving 성능과 분리한다.

CUDA Graph를 켠 2GPU DFlash K15에서 Agg TP2와 Native 1P/1DV를 실제로 대조했다. 같은 GPU, 요청, 도착 기록을 사용했다. 모두 128/128건을 완료했고 일반 SLO도 모두 충족했다.

| Workload | Architecture | Primary SLO requests | Goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) |
|---|---|---:|---:|---:|---:|
| LongBench, 3.2 req/s | Agg TP2 | 111/128 | 2.588 | 388.821 | 8.578 |
| LongBench, 3.2 req/s | Native 1P/1DV | 128/128 | 2.955 | 1,081.302 | 6.764 |
| 1K/512, 6 req/s | Agg TP2 | 128/128 | 5.531 | 55.442 | 3.467 |
| 1K/512, 6 req/s | Native 1P/1DV | 128/128 | 5.314 | 181.462 | 4.700 |

LongBench에서는 P/DV만 Primary SLO에 적격이었다. 1K/512에서는 Agg TP2가 두 지연 지표에서 앞섰다. 이 결과는 2GPU의 고정 구성 대조다. 3–5GPU의 Main Method 속도 향상으로 계산하지 않는다.

같은 2GPU의 EAGLE3 K5 LongBench에서는 두 배치가 Primary SLO에 적격이었다. Agg TP2는 116/128건 및 2.701 req/s였다. P/DV는 128/128건 및 2.941 req/s였다. 1K/512에서는 모두 128/128건이 적격이었고 Agg TP2의 goodput이 5.300 req/s로 P/DV의 5.124 req/s보다 높았다. 이 수치는 각각 한 독립 시작의 결과다.

3GPU의 DFlash K15 LongBench 6.4 req/s에서는 PV TP2+D와 Native 2P/1DV를 같은 물리 GPU에서 대조했다. 두 배치는 같은 1,280개 요청과 도착 기록을 사용했다. 도착 구간은 약 200초다. 두 배치 모두 1,280/1,280건을 완료했다.

| Architecture | Conventional SLO requests | Conventional goodput (req/s) | Primary SLO requests | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | Committed throughput (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 2P/1DV K15 | 1,279/1,280 | 6.280 | 1,146/1,280 | 1,041.960 | 11.247 | 4,040.081 | 1,429.353 |
| PV TP2+D K15 | 379/1,280 | 1.815 | 31/1,280 | 5,303.526 | 41.038 | 15,024.971 | 1,404.077 |

일반 SLO는 Native 2P/1DV만 적격이었다. Primary SLO에서는 Native도 90%에 6건 부족했다. PV TP2+D와 Native의 Primary goodput은 각각 0.148과 5.627 req/s였다. 이 비교는 TP 기반 PV/D가 고정 예산에서 streaming 제약에 취약한 사례다. 지연 차이 전체를 원격 통신으로 분류하지 않는다.

3GPU EAGLE3 K5 LongBench 7.2 req/s의 matched N128 한 시작에서도 Native 2P/1DV는 일반 SLO 128/128건을 충족했다. PV TP2+D는 24/128건이었다. TPOT p95는 각각 12.300과 44.739 ms/token이었다. Primary SLO는 각각 105/128건과 1/128건이었다. 둘 다 Primary SLO에서는 부적격이었다. 같은 K의 대조이며, K3를 고른 C8과의 직접 비교는 아니다.

PV TP2+D의 별도 Nsight 계측은 96건 중 87건을 완료했다. 두 Clean은 96/96건을 완료했다. 원본 계측에서 GPU에 연결되지 않은 kernel 기록은 576,066건이었다. 서버의 TP rank 시작 로그를 사용해 이 기록을 두 Target rank에 연결했다. 이는 사후 Diagnostic이다. 계측을 적격으로 승격하지 않는다.

10.486초의 관측 창에서 Target rank의 kernel-active 비율은 64.85%와 97.52%였다. Draft는 11.40%였다. Target 중 하나 이상이 active인 동안 Draft가 kernel-idle인 비율은 88.52%였다. 이름으로 식별한 collective의 합집합은 rank별 623.910 ms와 2,908.006 ms였다. 이 시간은 모든 TP collective 또는 반복 D/V 통신 시간이 아니다. Profile의 E2E p95는 두 Clean 평균보다 143.65% 높았다. 따라서 이 결과는 TP 기반 자원 불균형의 적격 근거가 아니다. Clean Serving의 성능 대조는 별개다.

순수 Agg TP3와 TP5는 Qwen3-8B의 head 배분을 지원하지 않는다. TP4는 이전 Phase에서 독립 Target AR 시작 사이에도 불일치를 보였다. 새 진단을 해당 불안정성의 해소로 확인하기 전에는 공식 성능 순위에 포함하지 않는다.

Phase X의 TP4 Target AR을 같은 GPU와 도착 기록에서 두 번 시작했다. Natural EOS는 25/48건, 1K/512는 19/48건만 전체 출력이 일치했다. 두 시작은 각각 모든 요청을 완료했다. 이 결과는 Draft 분리만으로 불일치를 설명할 수 없음을 보여준다. [Phase V TP4 진단](sd_pdv_phase5_runtime_equalization_and_strong_baseline_summary.md)의 Graph OFF 및 강제 NCCL Ring/Simple 대조도 원인을 확정하지 못했다. TP4는 `HOLD_CORRECTNESS`로 유지한다.

Native DFlash와 EAGLE3는 두 번째 AR과 각 workload에서 48/48건이 일치했다. 첫 AR과는 각각 25/48건과 19/48건이었다. PV TP4+D DFlash는 두 AR을 기준으로 Natural EOS 28/48·30/48건, 1K/512 17/48·16/48건이 일치했다. PV TP4+D EAGLE3는 각각 27/48·27/48건과 17/48·17/48건이었다. 일부 대조의 일치로 전체 경로를 승격하지 않는다. TP8은 미실행이다.

## 연구 판정

Track A는 2GPU 제어 조건의 비단조 곡선과 3GPU의 두 적격 점을 확보했다. 2GPU의 0.60→0.80 req/s에서 반복 경계가 커졌지만 이후 다시 줄었다. 3GPU high-load 구간은 `HOLD_MEASUREMENT`다. 4.8/6.4 req/s를 연결하거나 8.0 req/s의 미측정 비용을 채우지 않는다.

Track B는 `GO_ARCHITECTURE_TRADEOFF_CHARACTERIZATION`이다. TPOT 중심으로 범위를 제한하면 P/DV를 주요 실험 대상으로 삼을 근거가 있다. Agg가 앞선 사례와 동률이 있어, P/DV를 모든 서비스의 기본값으로 제안하지 않는다.

Track C는 평가 범위에서 `NO_INCREMENTAL_SD_ALLOCATION_BENEFIT`이다. K가 실용적인 선택 변수라는 근거는 확보했다. C8이 C7보다 좋은 worker 배분을 선택한 사례는 없다. C8의 제한적인 p95 이득도 독립 반복에서 사전 TTFT 기준을 지키지 못했다.

Allocation-first 대조에 대해서는 `NO_JOINT_OPTIMIZATION_HEADROOM`이다. 전체 조합을 관측한 적격 개발 조건 22개에서 Joint Oracle과 같은 goodput을 얻었다. Held-out에서 C6와 C7도 같은 구성을 골랐다. 이 결론은 측정한 후보에만 적용한다.

Track D는 Agg+TP2와 PV/D+TP2에서 `COMMON_PLATFORM_QUALIFIED`의 실제 비교를 확보했다. TP4는 정합성 HOLD로 남는다. 외부 공식 경로는 모델·정밀도·Serving 계약 또는 정합성 범위가 달랐다. 이를 근거로 공식 prior work보다 빠르다고 주장하지 않는다.

후속 연구에서는 강한 평균 수요 기반 배분을 유지하고, K 선택과 90% 부근의 feasibility 보정을 먼저 개선할 가치가 있다. 현재 결과는 round-aware 공동 최적화의 일반적인 성능 기여를 입증하지 않는다.

## GPU 예산과 보존

첫 GPU 실행부터 마지막 GPU 실행까지 5.585시간이 지났다. 실험 구간은 40.130 GPU-hours였다. 예약과 반납 시간까지 포함하면 40.262 GPU-hours다. 한도는 80 GPU-hours였다. 승인된 burner 구간은 실험 GPU-hours에 넣지 않았다.

트랙별 실험 GPU-hours는 A 4.065, B 1.209, C 28.921, D 4.531이다. B와 C가 공유한 개발 실행은 1.405 GPU-hours로 따로 기록했다. 새 개발 실행 35개의 합은 7.707 GPU-hours다. 이 값에는 서버 시작 시간이 포함된다. 이전 Phase의 History B/C 수집 비용은 포함되지 않는다. 공통 모델 선택의 근거가 충분해진 뒤 추가 탐색은 줄였다. 외부 환경 준비는 가능한 범위에서 CPU에서 수행했다. 정합성 또는 실행 관문을 넘지 못한 공식 경로에는 반복 성능 sweep을 하지 않았다.

등록한 예약 48개에 모두 종료 기록이 있다. 36개는 명령을 정상 종료했고 10개는 명령 실패 상태였다. 2개는 예약 전에 취소했다. 예약 안에 기록한 호출은 정상 종료 226개와 비정상 종료 12개였다. 명령의 정상 종료는 물리 계측의 적격 판정과 다르다.

실제 GPU 사용 구간은 같은 장치에서 중복되지 않았다. 예약한 계획의 해시도 바뀌지 않았다. 원자료 17,130개 파일의 SHA-256을 기록했다.

기존 Checkout 7개의 HEAD와 Git index가 바뀌지 않았다. TTS-PDV HEAD는 `a80c1bba119d32e4f0ae3b7da25a3c263fcb89bf`다. `resume_batch.json`의 SHA-256은 동일했다. 중단된 세 프로세스의 상태도 유지했다. 예약을 모두 반납한 뒤 승인 burner를 복원했다. GPU 0–7 각각의 새 로그에서 실제 토큰 생성 라운드를 확인했다. burner는 실행 상태로 유지한다.

## 자료 위치

구현과 분석 절차는 [Phase X README](../sd_pdv_phase10/README.md), [선택 모델](../sd_pdv_phase10/METHOD.md), [평가 계약](../sd_pdv_phase10/EVALUATION.md), [비용 정의](../sd_pdv_phase10/cost_definition.md), [외부 기준선 감사](../sd_pdv_phase10/UPSTREAM.md)에 있다. Git에는 실험 코드, 보고서와 [요약 표 및 PNG·PDF 그림](../sd_pdv_phase10/results/README.md)을 보존한다.

원본 요청, 출력 토큰열, 로그와 실행 영수증은 `/home/esjung/external/sd-pdv-phase10-20261213`에 있다. `final_release` 하위의 `motivation`, `architecture`, `headroom`, `heldout`, `external`은 트랙별 원자료 대조표다. `audit`에는 예약과 실행 명령, 소스·원자료 SHA-256, 보존 점검을 기록한다. `figures/index.html`에서 그림을 볼 수 있다. 외부 체크포인트와 비공개 입력은 커밋하지 않는다.
