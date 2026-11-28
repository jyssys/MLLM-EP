# Native 및 동일 GPU 수의 MoE 온라인 기준선

비교군은 GPU5/6과 원본 BF16 Qwen3-30B-A3B를 쓴다. 주 표는 대조마다 별도 서버 시작에서
동일 frozen arrival 및 같은 prompt·Fixed16 출력을 사용한 경우다. P/D KV 48 GiB, DP2 제어
48 GiB/복제본, DP2/EP2 제어 48 GiB/rank, TP2 제어 24 GiB/rank를 사용했다. TP2는
KV head 분할로 24 GiB/rank에서 같은 전체 모델 token 수를 확보한다. DP2 및 EP2는 실제 Decode
일을 양 rank에 나눌 수 있으므로 전체 물리 KV budget과 단일 D의 작업 배치가 다르다.

실용 예산은 DP2 64 GiB, EP2 및 TP2 84 GiB다. 각 실측 metadata의 memory·topology 확인값을
아래에 첨부했다. SLO는 TTFT 5,000 ms, TPOT 33 ms 및 관측된 모든 ITL 34 ms다. 질의가
첫 타임스탬프 기준 도착에서 마지막까지 drain하는 실제 시간으로 Joint Goodput을 계산했다.

## 16K/Fixed16 near capacity · 2.314 req/s

| Configuration | OK/offered | TTFT p95 (s) | TPOT p95 (ms) | ITL p99 (ms) | Decode SLO | Joint req/s | Identical outputs | Strict Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B3 Native PD | 64/64 | 2.732 | 3.744 | 7.164 | 64/64 | 2.230 | 64 | PASS |
| B0 DP2 B2048 | 64/64 | 1.024 | 59.082 | 83.015 | 41/64 | 1.495 | 46 | FAIL |
| B0 DP2 B8192 | 64/64 | 0.796 | 57.860 | 240.854 | 45/64 | 1.647 | 46 | FAIL |
| B0 DP2 controlled | 64/64 | 0.991 | 58.901 | 83.765 | 41/64 | 1.495 | 48 | FAIL |
| B1 EP2 AGRS | 64/64 | 1.525 | 214.090 | 286.221 | 16/64 | 0.579 | 38 | FAIL |
| B1 EP2 controlled | 64/64 | 1.698 | 203.478 | 281.927 | 16/64 | 0.579 | 38 | FAIL |
| B1 EP2 DeepEP HT | 64/64 | 3.167 | 408.094 | 1773.699 | 0/64 | 0.000 | 41 | FAIL |
| B2 TP2 | 64/64 | 0.850 | 99.451 | 144.912 | 25/64 | 0.914 | 40 | FAIL |
| B2 TP2 controlled | 64/64 | 0.842 | 99.229 | 144.843 | 25/64 | 0.914 | 40 | FAIL |
| B4 Token Suffix | 64/64 | 1.685 | 45.534 | 134.716 | 16/64 | 0.572 | 40 | FAIL |
| B5 Whole Deflection | 64/64 | 2.690 | 19.085 | 171.498 | 48/64 | 1.689 | 46 | FAIL |

## 16K/Fixed16 high load · 3.215 req/s

| Configuration | OK/offered | TTFT p95 (s) | TPOT p95 (ms) | ITL p99 (ms) | Decode SLO | Joint req/s | Identical outputs | Strict Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B3 Native PD | 64/64 | 7.109 | 3.269 | 8.648 | 64/64 | 1.717 | 64 | PASS |
| B0 DP2 B2048 | 64/64 | 1.492 | 62.333 | 84.994 | 24/64 | 1.178 | 45 | FAIL |
| B0 DP2 B8192 | 64/64 | 1.121 | 100.786 | 247.782 | 31/64 | 1.537 | 46 | FAIL |
| B0 DP2 controlled | 64/64 | 1.499 | 62.536 | 85.174 | 24/64 | 1.177 | 45 | FAIL |
| B1 EP2 AGRS | 64/64 | 2.101 | 274.536 | 303.288 | 4/64 | 0.195 | 36 | FAIL |
| B1 EP2 controlled | 64/64 | 2.016 | 245.395 | 291.616 | 4/64 | 0.194 | 39 | FAIL |
| B1 EP2 DeepEP HT | 64/64 | 3.067 | 299.637 | 569.338 | 0/64 | 0.000 | 38 | FAIL |
| B2 TP2 | 64/64 | 1.406 | 129.945 | 148.675 | 14/64 | 0.700 | 42 | FAIL |
| B2 TP2 controlled | 64/64 | 1.403 | 129.192 | 147.193 | 14/64 | 0.701 | 42 | FAIL |
| B4 Token Suffix | 64/64 | 2.892 | 75.953 | 338.650 | 5/64 | 0.233 | 41 | FAIL |
| B5 Whole Deflection | 64/64 | 4.959 | 19.420 | 175.170 | 46/64 | 1.795 | 50 | FAIL |

## Verbatim LongBench prompts, Fixed16 · 2.283 req/s

| Configuration | OK/offered | TTFT p95 (s) | TPOT p95 (ms) | ITL p99 (ms) | Decode SLO | Joint req/s | Identical outputs | Strict Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B3 Native PD | 24/24 | 1.860 | 15.588 | 22.058 | 22/24 | 2.250 | 24 | FAIL |
| B0 DP2 B2048 | 24/24 | 1.574 | 107.760 | 1026.563 | 11/24 | 1.157 | 17 | FAIL |
| B0 DP2 B8192 | 24/24 | 1.244 | 62.689 | 235.257 | 15/24 | 1.610 | 20 | FAIL |
| B0 DP2 controlled | 24/24 | 1.008 | 88.668 | 129.330 | 13/24 | 1.378 | 18 | FAIL |
| B1 EP2 AGRS | 24/24 | 1.185 | 157.850 | 541.114 | 6/24 | 0.640 | 17 | FAIL |
| B1 EP2 controlled | 24/24 | 1.479 | 156.369 | 519.475 | 5/24 | 0.533 | 16 | FAIL |
| B1 EP2 DeepEP HT | 24/24 | 1.244 | 171.557 | 296.066 | 0/24 | 0.000 | 18 | FAIL |
| B2 TP2 | 24/24 | 1.489 | 204.530 | 1049.621 | 3/24 | 0.326 | 15 | FAIL |
| B2 TP2 controlled | 24/24 | 0.769 | 52.578 | 131.835 | 12/24 | 1.302 | 15 | FAIL |
| B4 Token Suffix | 24/24 | 1.400 | 49.037 | 138.765 | 9/24 | 0.928 | 18 | FAIL |
| B5 Whole Deflection | 24/24 | 2.373 | 13.405 | 79.353 | 16/24 | 1.468 | 21 | FAIL |

## Worker weight 및 cache 증거

| Configuration | Worker ranks | Weights/rank (GiB) | Actual KV/rank (GiB) | Cache pages/rank | Routed Experts/rank | EP backend |
| --- | ---: | --- | --- | --- | --- | --- |
| B3 Native PD | 2 | 56.87/56.87 | 48.00/48.00 | 32768/32768 | 128/128 | —/— |
| B0 DP2 B2048 | 2 | 56.87/56.87 | 64.00/64.00 | 43690/43690 | 128/128 | —/— |
| B0 DP2 B8192 | 2 | 56.87/56.87 | 64.00/64.00 | 43690/43690 | 128/128 | —/— |
| B0 DP2 controlled | 2 | 56.87/56.87 | 48.00/48.00 | 32768/32768 | 128/128 | —/— |
| B1 EP2 AGRS | 2 | 29.87/29.87 | 84.00/84.00 | 57344/57344 | 64/64 | AgRsAll2AllManager/AgRsAll2AllManager |
| B1 EP2 controlled | 2 | 29.87/29.87 | 48.00/48.00 | 32768/32768 | 64/64 | AgRsAll2AllManager/AgRsAll2AllManager |
| B1 EP2 DeepEP HT | 2 | 29.87/29.87 | 84.00/84.00 | 57344/57344 | 64/64 | DeepEPHTAll2AllManager/DeepEPHTAll2AllManager |
| B2 TP2 | 2 | 28.45/28.45 | 84.00/84.00 | 114688/114688 | 128/128 | —/— |
| B2 TP2 controlled | 2 | 28.45/28.45 | 24.00/24.00 | 32768/32768 | 128/128 | —/— |
| B4 Token Suffix · first start · 종료 | — | — | — | — | — | — |
| B4 Token Suffix | 2 | 56.87/56.87 | 48.00/48.00 | 32768/32768 | 128/128 | —/— |
| B5 Whole Deflection | 2 | 56.87/56.87 | 48.00/48.00 | 32768/32768 | 128/128 | —/— |

파라미터의 실제 backing storage와 KV tensor storage를 합산했다. Residual runtime, allocator
reserve 및 device-used 관측은 원자료로 남겼다. True EP2는 TP1/DP2/EP2와 64개씩 서로 겹치지 않는
실제 Expert ID, 실제 all-to-all manager binding을 함께 확인한다.

[비교 원시 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/baselines/summary.json)

B1 EP2 DeepEP HT에서는 Runtime이 해당 Backend 제약에 따라 CUDA Graph를 비활성화했다. 표의 해당 arm은 활성화된 다른 실제 Backend와 별도의 native 설정이다.
