# H200 MoE PD Operator 및 Prefill Critical Path

같은 Native PD 중앙 구간에서 CUPTI GPU kernel을 역할·이름별로 분류했다. `Identified expert compute`는 `fused_moe_kernel`, `grouped_gemm_moe`, `fused_experts_kernel` 이름을 가진 GPU 작업이다. 일반 GEMM에는 QKV·O·router·이름으로 분리되지 않은 Expert kernel이 함께 있을 수 있다. MoE routing/combine 분류에 해당하는 이름은 파일의 분류 규칙에 명시했다. `exclusive`는 다른 분류의 GPU kernel과 겹치지 않은 관측 시간이다. Kernel 이름과 interval만으로 causal critical path, routing shape, Expert 이동의 실행 절약량을 확정할 수 없다.

| 프로파일 | Role | 분류 | Kernel union ms | Exclusive ms | Active 대비 | 증거 |
| --- | --- | --- | --- | --- | --- | --- |
| pd-observer/online/main_16k_profile | P0 | Attention | 16553.64 | 16553.64 | 46.8% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Identified MoE routing / combine | 762.06 | 762.06 | 2.2% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Identified expert compute | 11678.38 | 11678.38 | 33.0% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | KV cache write | 401.27 | 401.27 | 1.1% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Linear / GEMM | 3944.18 | 3944.18 | 11.1% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Norm | 620.95 | 620.95 | 1.8% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Other / unresolved | 1341.80 | 1341.80 | 3.8% | DIAGNOSTIC |
| pd-observer/online/main_16k_profile | P0 | Sampling | 88.73 | 88.73 | 0.3% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Attention | 6695.37 | 6695.37 | 46.7% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Identified MoE routing / combine | 309.77 | 309.77 | 2.2% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Identified expert compute | 4724.02 | 4724.02 | 33.0% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | KV cache write | 162.74 | 162.74 | 1.1% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Linear / GEMM | 1596.99 | 1596.99 | 11.2% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Norm | 252.55 | 252.55 | 1.8% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Other / unresolved | 544.83 | 544.83 | 3.8% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | P0 | Sampling | 35.89 | 35.89 | 0.3% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Attention | 566.30 | 566.30 | 23.6% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Identified MoE routing / combine | 44.04 | 43.99 | 1.8% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Identified expert compute | 678.26 | 675.60 | 28.2% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | KV cache write | 55.97 | 55.97 | 2.3% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Linear / GEMM | 663.67 | 663.67 | 27.6% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Norm | 111.99 | 111.99 | 4.7% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Other / unresolved | 184.25 | 181.57 | 7.7% | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | D0 | Sampling | 101.64 | 101.64 | 4.2% | DIAGNOSTIC |

## Scheduler geometry

이 자료는 매 네 번째 실행 요청의 scheduler output을 추출해 실제 query와 KV 행을 셌다. 대조가 없는 계측은 `DIAGNOSTIC`으로 분류했다.

| 실행 | Role | ROI samples | Batch sizes | Total query rows | Total KV p50/p95 | 증거 |
| --- | --- | --- | --- | --- | --- | --- |
| pd-sweep/online/p16k_geometry_shape | P0 | 3 | [1] | [16384] | 16384/16384 | DIAGNOSTIC |
| pd-sweep/online/p16k_geometry_shape | D0 | 53 | [1] | [1] | 16391/16398 | DIAGNOSTIC |

## Host 측 TTFT 경로 및 NIXL

Host segment는 성공한 native handoff 요청의 평균이다. `Client start → P result`는 P 대기와 prefill·내부 first-token·프록시 비용을 포함한다. `D submit → first token`은 D 대기와 handoff, first token을 포함한다. NIXL transfer counter는 별도의 계측 경계이며 TTFT segment와 합치지 않는다.

| 실행 | N | TTFT p95 ms | Arrival→Client 평균 ms | Client→P 평균 ms | P→D submit 평균 ms | D submit→First 평균 ms | NIXL bytes | NIXL Xfer 평균 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd-observer/online/main_16k_clean_after | 128 | 11540.91 | 0.84 | 6702.73 | 0.14 | 209.96 | 206158430208 | 148.876 |
| pd-observer/online/main_16k_clean_before | 128 | 11541.14 | 0.87 | 6642.20 | 0.15 | 216.85 | 206158430208 | 149.466 |
| pd-observer/online/matched_high | 64 | 7108.82 | 0.78 | 3617.23 | 0.19 | 217.79 | 103079215104 | 146.049 |
| pd-observer/online/matched_natural | 24 | 1860.39 | 0.93 | 1025.16 | 0.18 | 269.21 | 31992053760 | 150.092 |
| pd-observer/online/matched_near | 64 | 2731.88 | 0.96 | 1289.94 | 0.18 | 210.85 | 103079215104 | 146.268 |
| pd-observer/online/natural_eos | 24 | 1744.50 | 0.78 | 709.02 | 0.16 | 232.82 | 31992053760 | 133.782 |
| pd-observer/online/prime_16k | 24 | 2736.27 | 0.80 | 1183.97 | 0.15 | 222.08 | 38654705664 | 152.365 |
| pd-observer/online/steady_16k | 128 | 2473.38 | 0.89 | 1185.30 | 0.16 | 215.03 | 206158430208 | 147.589 |
| pd-observer/online/stress_16k | 128 | 14705.65 | 0.85 | 8213.58 | 0.19 | 206.34 | 206158430208 | 145.071 |
| pd-observer-light/online/light_16k_clean_after | 64 | 7189.46 | 0.92 | 3707.43 | 0.18 | 216.91 | 103079215104 | 148.836 |
| pd-observer-light/online/light_16k_clean_before | 64 | 7172.82 | 0.87 | 3671.98 | 0.18 | 212.42 | 103079215104 | 146.605 |
| pd-observer-light/online/prime_16k | 24 | 2693.08 | 0.74 | 1186.81 | 0.20 | 218.63 | 38654705664 | 151.561 |
| pd-sweep/online/moe_smoke | 8 | 808.79 | 0.86 | 194.22 | 0.13 | 239.34 | 6442450944 | 135.353 |
| pd-sweep/online/moe_smoke_aa | 8 | 361.91 | 0.84 | 193.19 | 0.13 | 146.46 | 6442450944 | 98.492 |
| pd-sweep/online/natural_100pct | 24 | 2043.14 | 0.88 | 1120.93 | 0.17 | 244.78 | 31992053760 | 147.403 |
| pd-sweep/online/natural_110pct | 24 | 2133.95 | 0.89 | 1297.32 | 0.15 | 234.44 | 31992053760 | 138.444 |
| pd-sweep/online/natural_80pct | 24 | 1860.35 | 1.15 | 1067.74 | 0.17 | 235.81 | 31992053760 | 135.611 |
| pd-sweep/online/p16k_100pct | 24 | 1797.83 | 0.80 | 879.33 | 0.09 | 222.59 | 38654705664 | 153.645 |
| pd-sweep/online/p16k_110pct | 24 | 2268.84 | 0.62 | 1024.94 | 0.16 | 210.46 | 38654705664 | 147.754 |
| pd-sweep/online/p16k_125pct | 24 | 2752.11 | 0.82 | 1227.40 | 0.20 | 229.18 | 38654705664 | 156.966 |
| pd-sweep/online/p16k_60pct | 24 | 1244.10 | 0.58 | 544.38 | 0.10 | 246.96 | 38654705664 | 171.646 |
| pd-sweep/online/p16k_80pct | 24 | 1193.56 | 0.80 | 627.89 | 0.11 | 219.59 | 38654705664 | 153.546 |
| pd-sweep/online/p16k_90pct | 24 | 1430.52 | 0.74 | 713.51 | 0.19 | 227.24 | 38654705664 | 157.817 |
| pd-sweep/online/p16k_o128_80pct | 24 | 1163.13 | 0.76 | 639.83 | 0.18 | 218.03 | 38654705664 | 144.071 |
| pd-sweep/online/p16k_o32_80pct | 24 | 1245.86 | 0.66 | 635.86 | 0.18 | 211.78 | 38654705664 | 142.718 |
| pd-sweep/online/p16k_o64_80pct | 24 | 1220.25 | 0.60 | 641.97 | 0.17 | 232.14 | 38654705664 | 162.656 |
| pd-sweep/online/p24k_110pct | 24 | 3984.88 | 1.64 | 1876.78 | 0.28 | 291.53 | 57982058496 | 199.504 |
| pd-sweep/online/p24k_80pct | 24 | 2104.69 | 0.92 | 1192.13 | 0.26 | 315.18 | 57982058496 | 215.513 |
| pd-sweep/online/p32k_110pct | 24 | 5942.78 | 0.82 | 2826.96 | 0.31 | 393.95 | 77271662592 | 278.940 |
| pd-sweep/online/p32k_80pct | 24 | 3216.06 | 0.81 | 1789.53 | 0.30 | 397.42 | 77271662592 | 288.012 |
| pd-sweep/online/p4k_110pct | 24 | 593.17 | 0.64 | 260.17 | 0.10 | 115.93 | 9663676416 | 52.296 |
| pd-sweep/online/p4k_80pct | 24 | 402.04 | 0.61 | 156.75 | 0.10 | 110.66 | 9663676416 | 53.958 |
| pd-sweep/online/p8k_110pct | 24 | 1015.96 | 0.62 | 464.94 | 0.13 | 139.48 | 19327352832 | 72.234 |
| pd-sweep/online/p8k_80pct | 24 | 602.22 | 0.70 | 292.05 | 0.14 | 132.62 | 19327352832 | 75.206 |

![operator_unions_1.svg](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/operator_unions_1.svg)

![operator_unions_2.svg](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/operator_unions_2.svg)

[요약 JSON 및 원시 자료 SHA-256](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/native_motivation.json)

`python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.motivation --raw-root ../h200_moe_idle_runs --out poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results/motivation --reports poc_flashvep/reports`
