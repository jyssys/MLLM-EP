# Direction B. 같은 배치 크기에서의 Expert locality GPU 측정

**CONDITIONAL_PHYSICAL_SIGNAL.** Expert 중첩을 높이면 in-process Native forward에서 작은 시간 절감이 재현됐다. 그 결과로 Prefill에 쓸 수 있는 온라인 창이 늘어나는지는 Direction C에서 별도로 확인했다.

같은 16K source 32개를 배치 크기 2/4/8/16에서 세 번 다르게 묶었다. 다른 길이에서는 B4로 각 16개 source를 사용했다. 각 arm은 동일 source를 한 번씩 포함했다. 원래 BF16 FA3 Prefill로 Paged KV와 첫 greedy sample을 만든 뒤 오프라인에서 준비된 요청을 함께 풀었다. CUDA Graph의 순수 Decode forward에 네 번의 반복을 사용했고, 각 실행에서 동일 (B), 고정64, 동일한 캐시 길이 범위, 실제 Prefill row 0개를 확인했다. Native 온라인의 비동기 scheduler와 NIXL handoff는 별도 실험에 해당한다.

높거나 낮은 중첩의 그룹은 별도 discovery 실행에서 관측한 B1 미래 route로 선택했다. 그룹 선택에는 `OFFLINE_ORACLE` 증거 수준을 적용한다. 별도로 실행한 GPU 시간은 `MEASURED_PHYSICAL`이다. 오른쪽 두 열은 반복별 group 중앙값 평균의 차이이며, 왼쪽 시간은 모든 step의 pooled 중앙값이다.

| 입력 / 배치 | High / Random / Low forward p50 (ms) | High 절감 vs Random | High 절감 vs Low | 동일 그룹 반복 p95 | High/Low greedy exact |
|---|---:|---:|---:|---:|---:|
| 4K / B4 | 6.751 / 6.958 / 7.076 | 2.97–3.10% | 4.76–5.01% | 0.153% | 16/16 |
| 8K / B4 | 7.135 / 7.384 / 7.409 | 2.49–2.87% | 3.59–3.86% | 0.383% | 16/16 |
| 16K / B2 | 6.107 / 6.165 / 6.189 | 1.70–2.04% | 2.14–2.25% | 0.296% | 32/32 |
| 16K / B4 | 7.894 / 8.127 / 8.175 | 3.15–3.53% | 3.90–4.02% | 0.388% | 32/32 |
| 16K / B8 | 10.975 / 11.406 / 11.460 | 3.36–3.59% | 4.06–4.11% | 0.242% | 32/32 |
| 16K / B16 | 15.837 / 16.226 / 16.377 | 2.00–2.16% | 2.97–3.11% | 0.176% | 32/32 |
| 24K / B4 | 8.714 / 8.858 / 8.901 | 1.57–1.63% | 1.96–2.19% | 0.332% | 16/16 |

16K B1 대조의 pooled forward p50은 5.034ms였다. 따라서 중첩이 높은 B2도 동일 물리 계약에서 B1 p50을 21.3% 초과했다. 배치로 token 처리량이 높아져도 개별 요청 step이 짧아진다는 보장은 없다. 이 GPU event에는 Native forward 구간이 들어가고 실제 온라인 수신과 요청 대기 시간은 별도다. 상대 비용 분석에는 같은 (B) 내의 matched arm을 사용했다.

별도 재시작에서 같은 group의 실제 routing을 재수집했다. 16K의 Native attention·fused Expert 실행에서 layer/step 평균 활성 Expert union은 아래와 같다. routing export의 전체 대조 126/126 groups에서 첫 clean 반복의 전체 토큰열이 일치했다.

| 16K 배치 | High / Random / Low 실제 활성 Expert union | 첫 15개의 High / Random / Low |
|---|---:|---:|
| B2 | 12.877 / 14.519 / 14.900 | 12.51 / 14.25 / 14.79 |
| B4 | 21.663 / 25.005 / 25.689 | 20.31 / 23.97 / 25.07 |
| B8 | 34.929 / 39.666 / 40.279 | 33.81 / 38.42 / 38.95 |
| B16 | 51.996 / 55.442 / 57.008 | 49.07 / 51.85 / 53.52 |

B4에서 평균 Expert union을 Random 대비 13.4% 줄였을 때, 전체 Native forward의 반복별 개선은 3.15–3.53%였다. 집합 크기는 HBM의 실측 weight 읽기 바이트와 구별된다. 진단 exporter가 활성화된 16K의 32개 요청은 같은 요청의 clean Prefill wall 중앙값 대비 median +1.38%, p95 +2.27%였다. 이는 단일 요청 물리 실험에서 얻은 비용이다. 압축 signature를 보낼 production overhead는 검증하지 않았다.

커널 범위를 분리한 CUPTI 재실행에서 2,876,094개의 이벤트를 손실 없이 수집했다. 16K B4 고중첩/무작위의 63-step 전체에서 식별한 Expert kernel 시간 합집합의 중앙값은 182.53/196.66ms였다. Attention은 132.35/132.47ms였다. B8의 Expert 시간은 269.52/296.78ms였다. 첫 버퍼는 295,102개의 이벤트가 빠져 분석에서 제외했다. 커널별 결과는 별도 관측 오버헤드 검증을 적용하지 않은 DIAGNOSTIC이며 바이트가 아닌 시간의 합집합이다. [연산별 raw 요약](../moe_pd_expert_aware_idle_consolidation/results/operators.json)

[실제 동일 배치 forward와 Expert union](../moe_pd_expert_aware_idle_consolidation/results/figures/02-matched-decode-expert-locality.png) · [반복과 토큰 parity 원시 요약](../moe_pd_expert_aware_idle_consolidation/results/summary.json)
