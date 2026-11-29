# Direction A. Expert 비용 변화와 Prefill 선택

**NO_GO_COST_HETEROGENEITY.** 동일 16K 요청의 Prefill GPU 시간이 요청별로 거의 일정했다. 실제 미래 Expert 히스토그램을 평가에서 제공하고도 강한 길이 대조군의 오차에서 약 8µs만 줄었다. 미실행 요청의 순서를 바꿀 근거가 부족했다.

한 H200에서 원본 BF16 Qwen3-30B-A3B를 사용했다. Native FA3와 TritonExperts, B16384, APC off를 유지했다. 처음 정해 둔 원본 문서 해시로 4K·8K·24K에서 각 16건, 16K에서 32건을 선택했다. 각 요청을 세 번 실행하고 CUDA forward clock에서 실제 Prefill 행을 합했다. 순위를 섞었고 테스트 요청을 관측 모드의 Top-8 히스토그램과 대응시켰다. 한 요청의 Prefill GPU 시간은 clean 반복 중앙값이다.

| 입력 | 고유 요청 | GPU 시간 중앙값 (ms) | 요청 간 p90−p10 / 중앙값 | 동일 요청 반복 절대편차 p95 | 활성 Expert 중앙값/층 | 길이 대조 MAE (ms) | 미래 Expert MAE (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 16 | 68.390 | 3.270% | 2.517% | 108 | 0.761 | 1.827 |
| 8K | 16 | 149.196 | 1.928% | 1.895% | 112 | 1.068 | 1.034 |
| 16K | 32 | 375.304 | 0.687% | 0.825% | 115 | 0.878 | 0.870 |
| 24K | 16 | 702.747 | 0.440% | 0.367% | 119 | 1.125 | 1.055 |

활성 Expert 외에 inverse Simpson 기준의 effective Expert, 가장 큰 Expert의 행 수, 16/32/64 타일의 패딩 대용 지표도 사용했다. 타일 패딩은 히스토그램에서 계산한 수량이다. 예측의 테스트 도메인은 fold마다 학습에서 제외했다. 같은 배치 크기와 정확히 같은 길이를 맞췄기 때문에 길이와 캐시 비용 대조의 Prefill 예측은 학습 fold의 평균이다. 16K에서 effective Expert와 시간의 Pearson 상관은 −0.15였다. 이 실험은 소규모 B1 물리 대조이며 장문 Natural request와 일반 dynamic batch 전체에는 같은 범위를 보장하지 않는다.

실행 전 저비용 Expert predictor와 request bypass는 승격하지 않았다. 먼저 계산한 미래 히스토그램은 `OFFLINE_ORACLE`이고 실제 원래 GPU 시간은 `MEASURED_PHYSICAL`이다.

부분 커널 진단에서 16K의 단일 Prefill GPU 활성 커널 시간 중앙값 371.47ms 중 식별된 Expert kernel의 중앙값은 122.26ms였다. 식별된 Attention의 중앙값은 172.75ms였다. 이전 별도 16K 온라인 P kernel trace에서 식별된 Expert kernel 합집합은 P busy의 32.97%였다. 두 관측은 DIAGNOSTIC이다.

[비용 및 Expert 분포](../moe_pd_expert_aware_idle_consolidation/results/figures/01-prefill-cost-and-expert-geometry.png) · [반복 측정과 fold별 수치](../moe_pd_expert_aware_idle_consolidation/results/summary.json)
