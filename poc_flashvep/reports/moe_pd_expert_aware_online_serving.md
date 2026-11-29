# Native PD와 Generic FIFO 온라인 대조

## Fixed16 재현

동일 H200 GPU5/6과 BF16 원본 체크포인트에서 고정 16K 입력, Fixed16 출력의 기존 128건 Poisson trace를 실행했다. 예정 도착부터 TTFT를 세었고 P 응답 처리와 D SSE 독자는 다른 CPU와 프로세스에 고정했다. 아래 Native 두 값은 같은 서버에서 후보 전후로 얻었다. N은 제출 요청 수다.

TPOT는 각 요청에서 관측된 SSE token 간격의 평균이고 TBT p99는 모든 요청의 관측 간격을 합한 뒤 계산했다. SSE 이벤트가 여러 토큰을 한 번에 보낸 경우 각 토큰에 동일한 도착 시각을 기록했다. Joint goodput의 분모는 처음 예정 도착부터 최종 요청 완료까지의 경과 시간이다. 관측할 token 간격이 없는 Natural EOS 요청은 Decode SLO 성공으로 계산하지 않는다.

| 예정 / 실현 req/s | 경로 | TTFT p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 절대 Decode | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|
| 2.314 / 2.271 | Native A/A | 2.630 / 2.713 | 3.410 / 3.417 | 4.729 / 4.852 | 128/128 | 2.158 / 2.151 |
| 2.314 / 2.271 | FIFO cap1 | 1.723 | 3.272 | 4.815 | 128/128 | 2.217 |
| 3.215 / 3.156 | Native A/A | 10.527 / 10.623 | 3.211 / 3.576 | 4.957 / 4.952 | 128/128 | 1.452 / 1.448 |
| 3.215 / 3.156 | FIFO cap1 | 3.098 | 3.667 | 4.758 | 128/128 | 2.900 |

2.314에서는 TTFT p95가 34.5–36.5% 감소했고 두 비교에서 Decode 보호를 통과했다. 24/128건이 D에서 전체 Prefill과 Decode를 수행했다. 3.215에서는 36/128건이 D-local이었고 더 빠른 Native A 대비 TPOT p95가 14.2% 올라 보호를 통과하지 못했다. 절대 기준에서 128건 모두 통과했다. FIFO의 Native P 완료에서 D 제출까지 p95는 각각 445.0ms와 470.2ms였고 Native p95는 약 7ms였다. 이 시간은 전체 TTFT에 포함했다. Greedy 토큰열은 각각 122/128과 121/128건이 일치했다.

## 512건 확인

128개 원본을 네 번씩 포함하는 별도 Poisson trace에서 APC를 끈 상태로 다시 실행했다. 예정/실현 부하는 2.314/2.394 req/s였다. TTFT p95는 두 Native 반복에서 6.080·5.672초, FIFO에서 2.206초였다. FIFO는 전체 512건을 완료했고 112건이 D-local이었다. 세 실행은 모두 절대 Decode 기준을 통과했다. FIFO의 TPOT p95 3.482ms는 각 Native의 3.258·3.369ms에서 각각 6.88%·3.36% 증가했다. TBT p99는 4.740·4.754ms에서 4.814ms로 증가했다. 따라서 새 반복의 strict 기준은 Native 한쪽에서만 통과했다. Joint goodput은 2.120·2.148→2.383 req/s였다. Native와 FIFO의 greedy 토큰열은 470/512건, D-local에서는 70/112건이 일치했다.

## 출력 길이에 따른 Generic 절충

16K 입력과 같은 64건 Poisson trace에서 출력만 변동시켰다. 실현 부하는 1.977 req/s였다. 수치는 Native→FIFO cap1이다.

| 출력 | TTFT p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 절대 Decode | Joint goodput (req/s) | D-local |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 | 1.802→1.693 | 3.354→3.578 | 4.742→5.083 | 64→64 | 1.934→1.938 | 8 |
| Fixed32 | 1.892→1.672 | 3.923→3.710 | 4.745→4.853 | 64→64 | 1.929→1.934 | 7 |
| Fixed64 | 1.849→2.659 | 7.250→4.111 | 24.051→4.658 | 39→64 | 1.170→1.840 | 2 |
| Fixed128 | 1.957→14.384 | 11.190→4.146 | 164.297→4.711 | 12→64 | 0.355→0.569 | 1 |
| Fixed256 | 1.968→46.914 | 20.490→4.190 | 171.330→4.780 | 2→64 | 0.056→0.085 | 0 |

Fixed64와 Fixed128에서 FIFO cap2 및 cap4도 실행했다. cap2와 cap4의 절대 Decode 통과는 Fixed64에서 각각 41/64·43/64, Fixed128에서 42/64·6/64였다. FIFO cap1에서 offload를 끈 대조도 절대 Decode를 64/64로 회복했고 TTFT가 Fixed64 2.604초, Fixed128 약 15.3초로 늘었다. 짧은 출력에서는 배치 기회가 드물었고, 긴 출력에서는 cap1이 충분한 Decode 속도를 지불하는 대신 요청을 D 앞에 대기시켰다.

## Packed NIXL Generic 대조

같은 16K N64 입력, arrival, GPU, KV 예산과 CPU 계약에서 NIXL의 cross-layer block layout을 적용했다. Native64의 전송 payload는 두 배치에서 각각 103.079GB로 같았다. 전송당 관측 descriptor 수는 37,736→672였고 Native NIXL의 평균 xfer는 150.10→8.39ms였다. Native128에서는 xfer 평균 151.10→10.37ms였다.

| 출력 | Packed 경로 | TTFT p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 절대 Decode | strict |
|---|---|---:|---:|---:|---:|---|
| Fixed64 | Native | 1.689 | 4.144 | 4.880 | 64/64 | 기준 |
| Fixed64 | FIFO cap1 | 1.935 | 3.947 | 4.765 | 64/64 | PASS |
| Fixed64 | FIFO cap2 | 1.554 | 5.036 | 5.915 | 64/64 | FAIL |
| Fixed128 | Native | 1.710 | 5.171 | 13.183 | 64/64 | 기준 |
| Fixed128 | FIFO cap1 | 7.251 | 4.105 | 4.787 | 64/64 | PASS |
| Fixed128 | FIFO cap2 | 1.960 | 5.162 | 12.423 | 64/64 | PASS |

Packed Native로 이전 Native의 Fixed64와 Fixed128 절대 Decode 실패가 줄었다. Packed Native 기준으로 보호를 충족하며 TTFT를 낮춘 FIFO 대조는 위 여섯 실행에서 관측되지 않았다. Fixed64 cap2의 TTFT는 8.0% 감소했고 TPOT p95와 TBT p99는 각각 21.5%와 21.2% 증가했다.

별도의 3.215 N128에서 Packed Native64의 TTFT p95는 9.848초였다. FIFO cap1은 8.532초로 13.36% 낮췄고 TPOT/TBT가 각각 3.65/1.29% 감소해 strict를 통과했다. 목표 TTFT 15%에는 미달했다. FIFO cap2는 6.115초까지 줄였으나 TPOT p95와 TBT p99가 21.72% 및 69.08% 증가했다. Packed Native128의 9.819초에 대해 cap1 및 cap2는 각각 33.274초와 14.582초였다. 모든 Packed cap1/cap2 실행은 128/128 절대 Decode였고, Packed Native128은 127/128이었다.

## 동일 2-GPU Aggregated 대조

16K/Fixed16 N64, 예정 2.314의 같은 trace와 독립 SSE 독자를 사용했다. 각 원래 시스템의 practical Paged KV 예산과 배치 토큰 설정을 유지했다. DP2/EP2의 worker 두 개에서 실제 BF16 routed weight 소유 범위가 각각 Expert 0–63과 64–127임을 확인했다. 동작 중인 EP group은 rank 0·1과 `AgRsAll2AllManager`를 보고했고 각 Attention TP는 1이었다.

| 설정 | GPU당 KV (GiB) | TTFT p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 절대 Decode | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Native PD | 48 | 1.802 | 3.354 | 4.742 | 64/64 | 1.934 |
| FIFO cap1 | 48 | 1.693 | 3.578 | 5.083 | 64/64 | 1.938 |
| DP2 B2048 | 64 | 0.947 | 33.804 | 83.410 | 46/64 | 1.417 |
| DP2/EP2 B8192 | 84 | 1.169 | 165.014 | 277.444 | 22/64 | 0.678 |
| TP2 B8192 | 84 | 0.722 | 52.675 | 145.039 | 33/64 | 1.025 |

예정 3.215의 동일한 N64 control에서 절대 Decode는 DP2 31/64, DP2/EP2 10/64, TP2 19/64였다. 이 practical 대조 세 가지는 표에서 Native PD보다 TTFT가 낮았으나 절대 Decode 95% 기준에 미달했다. [Pareto](../moe_pd_expert_aware_idle_consolidation/results/figures/11-aggregate-practical-pareto.png)

## 원본 Natural EOS

원래 장문 LongBench 64건에 EOS를 허용하고 상한 128토큰을 적용했다. 예정/실현 부하는 2.314/1.938 req/s였다. 첫 비교에서 TTFT p95는 2.408→1.653초, TPOT p95는 12.03→4.07ms, TBT p99는 24.01→4.89ms, 절대 Decode는 54→64건, Joint goodput은 1.638→1.943 req/s였다. 7/64건이 D-local이었다. 공식 QA F1 및 GovReport ROUGE-L의 표본 평균은 34.793→34.846점이었다. 출력 길이는 64/64 동일했고 토큰열은 57/64, D-local 토큰열은 6/7 일치했다. 두 경로에서 13/64건이 생성 상한에 닿았다. 이 결과는 Generic FIFO의 소표본 품질 비교다. [공식 채점 코드](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)

독립 재시작 후 Native 두 반복의 TTFT p95는 2.435와 1.475초였고 FIFO는 1.624초였다. 모든 Native 비교에서 보호 기준을 충족했으며 절대 Decode도 55/64에서 64/64로 올라갔다. TTFT 개선은 더 빠른 Native 비교에서 재현되지 않았다. 같은 cap1에서 offload를 끈 대조의 TTFT p95는 1.697초였고 절대 Decode 64/64, Joint goodput 1.942 req/s였다. FIFO의 별도 채점 차이는 Native 앞·뒤 대비 +0.0333·−0.0102점이었다. 전체 token 일치는 60/64·62/64였고 출력 길이는 모두 일치했다.

[Fixed64 Pareto](../moe_pd_expert_aware_idle_consolidation/results/figures/07-online-pareto-output64.png) · [Fixed128 Pareto](../moe_pd_expert_aware_idle_consolidation/results/figures/07-online-pareto-output128.png) · [D-local 완료 및 Native handoff 대기](../moe_pd_expert_aware_idle_consolidation/results/figures/08-useful-work-and-handoff.png)
