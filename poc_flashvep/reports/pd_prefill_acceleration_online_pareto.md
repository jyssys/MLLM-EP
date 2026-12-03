# PD + Prefill Acceleration: Online 성능과 SLO

이 표는 실제 H100 Online Screening을 요약한다. 요청은 고정된 Open-loop Arrival Trace를 따른다. Latency는 완료 요청으로 계산했다. SLO 비율은 전체 Offered Request를 분모로 삼았다. Goodput은 Joint SLO를 통과한 Request 수를 최초 예정 도착부터 마지막 종료까지의 초로 나눈 값이다.

TTFT는 예정 도착부터 Client 첫 Token까지의 시간이다. TPOT는 첫 Token과 마지막 Token 사이의 시간을 후속 Token 수로 나눈 값이다. TBT p99는 Client가 관측한 양의 Token 전달 간격을 사용한다. Decode Pass에는 TPOT ≤33 ms와 모든 양의 간격 ≤34 ms가 필요하다. Joint Pass에는 TTFT ≤5초도 필요하다. 이 표의 Finite-cohort Rate는 지속 가능한 처리 용량이 아니다.

## A. Qwen3.5-9B: Native Hybrid + Prefix Cache

`MEASURED_ONLINE_SCREEN` · vLLM `0.32.0+cu129` · H100 2개 · BF16 가중치·FP32 recurrent state · 같은 16,384/16 반복 Prefix · Nominal 2 req/s, Realized 1.7323 req/s · 각 Arm 32/32 완료 · 첫 4-arm 비교, 각 Arm 1 Start.

| Arm | TTFT p50 / p95 / p99 (ms) | TPOT p95 (ms) | TBT p99 / max (ms) | 첫→둘째 p95 (ms) | Raw Output (tok/s) | Joint (req/s) | Decode / Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agg OFF | 485.67 / 685.34 / 817.30 | 33.63 | 212.95 / 221.06 | 154.36 | 27.74 | 1.246 | 23/32 · 23/32 |
| Agg ON | 117.87 / 358.12 / 365.17 | 5.89 | 8.91 / 21.06 | 6.21 | 28.31 | 1.769 | 32/32 · 32/32 |
| PD OFF | 1,022.09 / 2,268.62 / 2,503.69 | 5.63 | 7.62 / 10.25 | 3.94 | 27.23 | 1.702 | 32/32 · 32/32 |
| PD ON | 213.57 / 348.95 / 383.68 | 6.38 | 19.58 / 40.43 | 6.47 | 28.18 | 1.706 | 31/32 · 31/32 |

네 Arm의 전체 출력 Token ID가 32/32에서 일치했다. 이 일치는 해당 반복 Prefix Trace에 한정한다. 다른 4K/128 Diagnostic에서 vLLM 0.32 Agg/PD는 12/32에서만 일치했다. 두 체크포인트를 비교해 Hybrid Attention의 인과효과를 계산하지 않았다. 자연 EOS Task 품질은 검증하지 않았다.

첫 Start의 TTFT p95는 Agg에서 47.74%, PD에서 84.62% 감소했다. 점추정상 이득이 PD에서 줄지 않았다. 반면 PD에서 TBT p99와 TPOT p95는 각각 2.571배와 1.133배였다. 절대 Decode는 31/32(96.875%)로 95%를 넘었지만, 상대 5% 비열등성 조건을 지지하지 않는다. 전체 Joint Goodput의 점추정은 1.702→1.706 req/s에 그쳤다. 이 네 Arm을 세 번씩 독립 실행한 결과로 해석하지 않는다.

[Hybrid 원시 증거 및 품질 검사](../pd_prefill_acceleration_composability/hybrid/README.md). [원인 분석](pd_prefill_acceleration_bottleneck_attribution.md).

### Hybrid PD 독립 재시작

동일한 Trace에서 PD OFF/ON을 각각 독립 서버 3회로 비교했다. 세 쌍의 실행 순서를 교차했다. 여섯 실행의 총 192개 요청은 동일 Agg 기준의 출력 Token ID와 일치했다. CI는 Pair별 로그 비율에 대한 95% t 구간이다. 요청이나 Token을 독립 서버 시작으로 세지 않았다.

| 지표 | APC ON/OFF 기하평균 비율 [95% CI] |
|---|---:|
| TTFT p95 | 0.145 [0.128, 0.164] |
| Client TBT p99 | 2.470 [1.969, 3.099] |
| TPOT p95 | 1.166 [1.093, 1.245] |
| Joint Goodput | 1.00261 [1.00179, 1.00342] |

각 OFF 실행은 Decode 32/32를 통과했다. 각 ON 실행은 31/32(96.875%)였다. ON은 절대 95% Gate를 통과했다. TBT와 TPOT의 상대 5% Gate는 둘 다 실패했다. Goodput 개선은 0.261%였다. 15% Method GO 기준에 못 미친다. 다른 Arrival Seed와 자연 EOS는 미검증이다. [Start별 CSV](../pd_prefill_acceleration_composability/hybrid/pd032_apc_paired_n3.csv).

## B. Qwen3-8B: Dense Prefix Cache

`MEASURED_ONLINE_SCREEN`, 출력 정합성 미통과. vLLM `0.26.0+cu129`, GPU 2–3, 동일 16,384/16 반복 Prefix, Nominal 3 req/s, Realized 2.4098 req/s. Warmup은 제외했다. 각 Arm은 32/32개를 완료했다.

| Arm | TTFT p50 / p95 / p99 (ms) | TPOT p95 (ms) | TBT p99 / max (ms) | 첫→둘째 p95 (ms) | Raw Output (tok/s) | Joint (req/s) | Decode / Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agg OFF | 631.46 / 1,201.92 / 1,251.03 | 104.45 | 293.51 / 299.80 | 272.40 | 36.50 | 0.998 | 14/32 · 14/32 |
| Agg ON | 208.31 / 227.27 / 258.65 | 16.55 | 42.13 / 144.21 | 19.00 | 38.89 | 2.127 | 28/32 · 28/32 |
| PD OFF | 2,216.47 / 3,459.75 / 3,714.76 | 6.28 | 11.11 / 32.86 | 3.37 | 31.03 | 1.939 | 32/32 · 32/32 |
| PD ON | 295.73 / 441.27 / 537.92 | 7.24 | 22.13 / 30.68 | 12.33 | 38.64 | 2.415 | 32/32 · 32/32 |

TTFT p95의 점추정 개선율은 Agg 81.09%, PD 87.25%였다. 엄격한 전체 Token 비교에서는 Agg OFF/ON 30/32, PD OFF/ON 24/32, Agg OFF/PD OFF 28/32가 일치했다. 따라서 효과의 크기는 정합성을 확인하지 못한 Screening 수치다. Qwen3.5-9B의 정합성 통과 셀과 합치지 않는다.

동일한 PD 비교에서 P HTTP 평균은 2,104.61→205.62 ms, D 제출→첫 Token 평균은 175.32→81.39 ms였다. TBT p99는 11.11→22.13 ms로 증가했다. 평균 단계 지연과 요청 내부 간격의 Tail은 같은 지표가 아니다.

vLLM 0.32의 동일 Trace에서 Agg p95는 1,207.13→223.65 ms, PD p95는 3,560.37→445.52 ms였다. Agg OFF/ON은 26/32, PD OFF/ON은 30/32가 정확히 일치했다. 별도의 APC ON Page Size 대조는 32/32가 일치했으며, Page16→Page128의 TTFT p95는 445.52→409.55 ms였다. 참고: [전송량, Descriptor 및 Layout 근거](pd_prefill_acceleration_bottleneck_attribution.md#native-page-size-대조).

## C. DeepSeek-V2-Lite-Chat: Prefill Context Parallelism

`MEASURED_ONLINE_SCREEN`, 품질 보류. vLLM 0.32·H100 4개·BF16·Block16·MoE Padding Skip OFF. A0는 Agg DP4, A1은 Agg PCP2 Replica 2개다. P0는 P DP2 + D DP2다. P1은 P PCP2 + D DP2다. P1은 별도 [ACK Correctness Fix](pd_prefill_acceleration_bottleneck_attribution.md)를 적용했다. GPU 수와 P/D 역할 예산은 같지만, 논리 Queue 수와 KV Pool 구조는 다르다.

| 16,384/16, N32 | Arm 비교 | TTFT p95 (ms) | TBT p99 (ms) | Decode Pass |
|---|---|---:|---:|---:|
| Nominal 2, Realized 1.607 req/s | A0 → A1 | 291.28 → 239.84 | 5.77 → 59.51 | 32/32 → 29/32 |
| Nominal 2, Realized 1.607 req/s | P0 → P1 | 497.19 → 529.70 | 9.58 → 10.27 | 32/32 → 32/32 |
| Nominal 5, Realized 4.016 req/s | P0 → P1 | 631.79 → 741.19 | 9.26 → 12.10 | 32/32 → 32/32 |

Nominal 2에서 Agg의 TTFT p95는 17.66% 줄었다. 같은 조건에서 PD TTFT p95는 6.54% 늘었다. P0/P1 출력의 엄격한 비교는 20/32만 일치했다. Agg PCP도 Decode 절대 95% Gate를 통과하지 못했다. 성능점은 원인 선별에만 사용한다. 적격한 Negative Composability 또는 원본 정확도 보존의 증거로 승격하지 않는다.

## D. Qwen3-8B: Native Attention Backend

`FAILED_EXECUTION` · vLLM 0.26 FlashAttention 2의 Native Agg와 PD의 P가 초기 Warmup에서 `_vllm_fa2_C.varlen_fwd` 호출 중 `CUDA error: the provided PTX was compiled with an unsupported toolchain`으로 종료됐다. 고정된 서버 설치의 지원 문제다. 두 Engine은 FlashAttention 2 성능 수치를 만들지 않았다. FlashAttention 3 대조는 실행했다.

`MEASURED_ONLINE_SCREEN`, Full-token 정합성 미통과. vLLM 0.32 · H100 GPU 0–1 · BF16 · APC OFF · 동일 16,384/16 distinct-prompt Trace · Realized 2.4098 req/s · Arm당 32/32 완료. FlashInfer와 FlashAttention 3를 각각 Agg와 P/D 양쪽에 적용했다.

| Arm | TTFT p95 (ms) | TPOT p95 (ms) | TBT p99 (ms) | Decode Pass | Joint (req/s) |
|---|---:|---:|---:|---:|---:|
| Agg FlashInfer | 1,269.14 | 111.61 | 303.65 | 14/32 | 0.994 |
| Agg FlashAttention 3 | 1,209.88 | 106.18 | 295.36 | 14/32 | 1.000 |
| PD FlashInfer | 4,124.63 | 6.90 | 8.41 | 32/32 | 1.854 |
| PD FlashAttention 3 | 3,616.03 | 6.98 | 8.94 | 32/32 | 1.912 |

FlashInfer 대비 FlashAttention 3의 TTFT p95 개선율은 Agg 4.67%, PD 12.33%였다. Agg 개선율이 사전 기준 5%를 넘지 않아 Retention 비율을 계산하지 않았다. Strict Token 일치는 Agg 25/32, PD 24/32였다. Engine Prefill Histogram은 Agg 695.53→652.08 ms, P 817.02→789.25 ms였다. P-only GPU Kernel 속도나 구조적 Composability 효과를 입증하지 않았다. 새 Native Attention 가속기를 구현하지 않았다.

## Evidence 경계

정확히 일치한 반복 Prefix 셀과 엄격한 일치를 통과하지 못한 일반 Prompt 셀은 서로 다른 증거다. 운영 적격성을 결정할 때 성공 여부를 평균내지 않는다. 동일 시간대에 다른 GPU 실험이 실행되었다. 결과는 Screening으로 표시한다. 단일 서버 시작에는 Start-level CI를 부여하지 않는다.
