# Decode 보호와 MoE 온라인 승격

## 승격 여부

A/B/C 모두 통신을 포함한 물리 대조에서 강한 같은 자원 기준선을 넘는 10–15% 수준의 Prefill 가능성을 확보하지 못해 Native vLLM Online 경로에 통합하지 않았다. A/B는 같은 D용 Expert 할당의 Whole-token control에 밀렸으며, C는 실제 파이프라인 중첩으로 serial remote보다 빨라졌으나 같은 두 GPU의 DP2 대비 최고 paired 개선이 0.82%였다. [물리 A/B 및 같은-work 대조](moe_pd_expert_split_physical.md) · [물리 C 및 통신](moe_pd_attention_expert_pipeline.md)

최종 candidate TTFT 15%, TPOT/ITL 각각 +5%, 절대 95% 및 Native 비열등, task quality는 `NOT_RUN`이다. Native와 동일 도착열의 B0/B1/B2/B3/B4/B5만 온라인 성능 결론에 사용한다. B4는 미리 고정한 page-aligned P prefix와 원본 prompt의 합법적인 D suffix이며, B5는 P에 일정량 대기가 있고 D client가 비었을 때 전체 요청을 보내는 직접 구현이다. 공개 Kairos와 FluidPD end-to-end 재현은 별도로 취급한다. [같은 GPU 수·같은 입력의 실측 표](moe_pd_native_aggregated_baselines.md) · [Prior work와 공개 소스](moe_pd_idle_compute_prior_work.md)

## Native clean reference

| Workload | 완료 | TTFT p95 | TPOT p95 | ITL p99 | Decode SLO | Joint req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K Fixed16, QPS 2.314 N64 | 64/64 | 2.732 s | 3.744 ms | 7.164 ms | 64/64 | 2.230 |
| 16K Fixed16, QPS 3.215 N64 | 64/64 | 7.109 s | 3.269 ms | 8.648 ms | 64/64 | 1.717 |
| 원본 장문 Fixed16, QPS 2.283 N24 | 24/24 | 1.860 s | 15.588 ms | 22.058 ms | 22/24 | 2.250 |
| 원본 장문 EOS 허용, QPS 1.8 N24 | 24/24 | 1.744 s | 7.728 ms | 65.102 ms | 19/24 | 1.518 |

EOS 허용 arm의 18개가 128-token cap 미만을 생성했고 6개가 cap 길이를 생성했다. P-only 측정용 discarded token과 다르게 전송 중인 출력의 각 token ID를 받은 실제 SSE 시간을 쓴다. 여러 token이 같은 SSE에 담기는 경우 관측 시각을 공유한다. TTFT는 open-loop scheduled arrival부터, TPOT는 첫 출력 이후 ITL 평균, ITL p99는 client event에서 확인한 간격의 pooled percentile이다. 동일 요청의 task correctness를 공식 채점한 검증은 이 수치 범위에서 `NOT_RUN`이다.

N8의 Native A/A는 각 8/8 완료했고 full Fixed16 sequence는 7/8 일치했다. 한 요청에서 7번째 token이 처음 달랐다. P/D의 실제 trace 키를 동일하게 고정한 N128 before/profile/after에서는 128/128 sequence가 일치했다. Candidate A/B/C의 물리적 hidden/KV/Layer 정합성과 독립적인 online task 검증은 다른 증거다. [관측 및 정확성 원자료](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/native_motivation.json)

## 기존 방법의 실제 trade-off

3.215 req/s의 matched 16K/16 N64에서 B5 Whole-request Deflection은 6/64건을 D에서 시작했다. TTFT p95는 Native **7.109→4.959 s**로 **30.24%** 줄고 Joint Goodput은 **1.717→1.795 req/s**로 **4.57%** 증가했다. TPOT p95는 **3.269→19.420 ms**, ITL p99는 **8.648→175.170 ms**, 절대 Decode는 **64/64→46/64**였다. Native 엄격 Decode는 실패했고 절대 Decode도 95% 미달이다. QPS2.314은 TTFT가 **2.732→2.690 s**, Decode가 **64/64→48/64**였다. B5는 candidate 결과가 아닌 generic baseline이다. [Native와 paired online 원자료](moe_pd_native_aggregated_baselines.md)

동일한 high load의 B4는 **12,288-token P prefix와 4,096-token D suffix**를 사용했다. 64건 모두 P에서 16-token page 768개를 발행했고 D가 native NIXL로 prefix를 import했다. TTFT p95는 **2.892 s**로 59.32% 감소했으며, TPOT p95 **75.953 ms**, ITL p99 **338.650 ms**, 절대 Decode **5/64**, Joint **0.233 req/s**였다. QPS2.314에서 TTFT는 **1.685 s**, 절대 Decode는 **16/64**였다. 고부하 B4/B5의 전체 greedy sequence는 Native와 각각 **41/64**, **50/64** 일치했다. 변경된 분할·batch 조건에서 수치 재현 원인과 task quality 비열등은 미검증이다. B4의 첫 시작은 stock NIXL scheduler가 prefix 길이 대신 전체 prompt를 예약해 warmup 때 종료됐다. 성공한 재시도는 export 길이와 page 정렬을 검사하는 exact-prefix scheduler만 사용했고 native worker의 전송과 모델은 그대로 유지했다. [B4 장치 경로](../moe_pd_prefill_heavy_idle_compute_discovery/token_connector.py) · [실패 기록](../moe_pd_prefill_heavy_idle_compute_discovery/results/setup_failures.json)

같은 고부하에서 DP2 B8192, TP2 B8192와 실제 DP2/EP2 AGRS는 각각 TTFT p95 **1.121/1.406/2.101 s**였다. 절대 Decode SLO는 **31/64**, **14/64**, **4/64**였다. EP2 두 rank는 BF16 Expert 64개씩을 실제로 분할했다. EP2 실용 예산은 rank별 weight 29.871 GiB와 KV 84 GiB를 사용했다. Native가 사용한 전체 모델의 Decode 분리가 이 측정의 낮은 TBT를 유지한 대조다. [EP mapping과 모든 tail 지표](moe_pd_native_aggregated_baselines.md)
