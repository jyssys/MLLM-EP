# SD-PDV Phase III online tables

Each comparison uses an identical physical GPU pair and request trace within its start. Latency and rate entries in the repeat tables are medians across server starts. Counts include each offered request in every repeat. They do not represent distinct prompts.

Burst metrics describe positive gaps between token emissions. SLO goodput uses the full arrival-to-drain interval. SLO failure counts can overlap.

## Independent K5, 4K/256, 4.50 req/s, GPUs 2–3

| Placement | Starts | TTFT p50/p95/p99 (ms) | TPOT p50/p95/p99 (ms/token) | Burst p95/p99 (ms) | E2E p95 (s) | Committed tok/s | Completed req/s | SLO count / offered | SLO goodput (req/s) | Greedy exact / offered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Agg AR DP2 | 3 | 200.93 / 291.04 / 367.33 | 31.78 / 34.77 / 35.00 | 130.26 / 139.79 | 9.07 | 1001.28 | 3.91 | 279/384 | 2.48 | 384/384 |
| Native PD AR | 3 | 712.42 / 2127.84 / 2218.41 | 26.59 / 28.45 / 28.75 | 34.19 / 101.42 | 9.12 | 940.19 | 3.67 | 384/384 | 3.67 | 384/384 |
| Agg SD DP2 | 3 | 283.62 / 517.16 / 566.98 | 17.33 / 25.66 / 28.19 | 178.80 / 187.73 | 6.87 | 1056.16 | 4.13 | 41/384 | 0.39 | 384/384 |
| Native P/DV | 3 | 2069.60 / 3976.39 / 4153.24 | 17.34 / 25.35 / 26.76 | 126.07 / 171.16 | 8.85 | 923.38 | 3.61 | 358/384 | 3.35 | 384/384 |
| Single-weight ring PV/D | 3 | 7401.79 / 14796.03 / 15455.64 | 28.42 / 41.11 / 44.75 | 212.56 / 326.47 | 20.33 | 682.64 | 2.67 | 0/384 | 0.00 | 384/384 |

| Start | Evaluation set | Expected arms observed | Best measured Native arm | PV/D SLO | Native SLO | PV/D goodput | Native goodput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | SOURCE_VARIANT | 5/5 | Native PD AR | 1/128 | 128/128 | 0.02 | 3.84 |
| s2 | CONFIRMATORY | 5/5 | Native PD AR | 0/128 | 128/128 | 0.00 | 3.53 |
| s3 | CONFIRMATORY | 5/5 | Native PD AR | 0/128 | 128/128 | 0.00 | 3.67 |
| s4 | CONFIRMATORY | 5/5 | Native PD AR | 0/128 | 128/128 | 0.00 | 3.80 |
| long | SUSTAINED | 5/5 | Native PD AR | 0/512 | 464/512 | 0.00 | 3.78 |

## Independent K8, 1K/512, 5.50 req/s, GPUs 6–7

| Placement | Starts | TTFT p50/p95/p99 (ms) | TPOT p50/p95/p99 (ms/token) | Burst p95/p99 (ms) | E2E p95 (s) | Committed tok/s | Completed req/s | SLO count / offered | SLO goodput (req/s) | Greedy exact / offered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Agg AR DP2 | 3 | 96.83 / 109.92 / 139.12 | 22.39 / 22.84 / 23.00 | 35.83 / 41.46 | 11.77 | 1874.95 | 3.66 | 384/384 | 3.66 | 384/384 |
| Native PD AR | 3 | 1649.86 / 4648.27 / 4784.66 | 21.07 / 21.46 / 21.47 | 22.94 / 28.85 | 15.34 | 1680.11 | 3.28 | 365/384 | 3.28 | 384/384 |
| Agg SD DP2 | 3 | 208.63 / 254.01 / 275.60 | 12.20 / 19.13 / 20.00 | 92.03 / 95.85 | 9.96 | 1975.74 | 3.86 | 384/384 | 3.86 | 384/384 |
| Native P/DV | 3 | 610.79 / 772.03 / 823.88 | 13.20 / 20.19 / 21.61 | 94.74 / 124.38 | 11.17 | 1915.14 | 3.74 | 384/384 | 3.74 | 384/384 |
| Single-weight ring PV/D | 3 | 426.66 / 2481.77 / 3573.66 | 17.64 / 28.06 / 29.39 | 176.36 / 208.44 | 14.74 | 1785.69 | 3.49 | 40/384 | 0.29 | 384/384 |

| Start | Evaluation set | Expected arms observed | Best measured Native arm | PV/D SLO | Native SLO | PV/D goodput | Native goodput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | CONFIRMATORY | 5/5 | Agg SD DP2 | 11/128 | 128/128 | 0.29 | 3.86 |
| s2 | CONFIRMATORY | 5/5 | Agg SD DP2 | 10/128 | 128/128 | 0.27 | 3.83 |
| s3 | CONFIRMATORY | 5/5 | Agg SD DP2 | 19/128 | 128/128 | 0.55 | 4.00 |
| long | SUSTAINED | 5/5 | Agg SD DP2 | 6/512 | 512/512 | 0.05 | 5.19 |

## Sustained arrivals and drain

| Run | Architecture | N | QPS | Arrival window (s) | Completed / exact | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (s) | Committed tok/s | Completion rate during arrivals | Client backlog slope (req/s) | SLO attainment (count/N) | SLO goodput (req/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w1_k5_confirm_long_ar | agg | 512 | 4.5 | 113.15 | 512 / 512 | 312.95 | 36.19 | 9.44 | 1100.63 | 4.79 | 0.04 | 296/512 | 2.49 |
| w1_k5_confirm_long_ar_pd | pd | 512 | 4.5 | 113.15 | 512 / 512 | 5586.51 | 28.61 | 12.76 | 1068.13 | 4.43 | 0.34 | 464/512 | 3.78 |
| w1_k5_confirm_long_sd | agg | 512 | 4.5 | 113.15 | 512 / 512 | 581.69 | 26.23 | 7.05 | 1125.34 | 4.76 | 0.02 | 15/512 | 0.13 |
| w1_k5_confirm_long_sd | dynamic | 512 | 4.5 | 113.15 | 512 / 512 | 59495.71 | 41.37 | 66.32 | 735.79 | 2.96 | 1.77 | 0/512 | 0.00 |
| w1_k5_confirm_long_sd | pd | 512 | 4.5 | 113.15 | 512 / 512 | 10962.15 | 26.87 | 16.18 | 1041.47 | 4.19 | 0.54 | 256/512 | 2.03 |
| w1_snapshot_long | agg | 256 | 1.35 | 188.89 | 256 / 256 | 283.27 | 18.92 | 5.08 | 340.61 | 1.34 | -0.00 | 256/256 | 1.33 |
| w1_snapshot_long | dynamic | 256 | 1.35 | 188.89 | 256 / 256 | 220.39 | 35.87 | 9.35 | 335.25 | 1.36 | -0.00 | 3/256 | 0.02 |
| w1_snapshot_long | pd | 256 | 1.35 | 188.89 | 256 / 256 | 504.97 | 17.46 | 4.90 | 340.35 | 1.34 | -0.00 | 256/256 | 1.33 |
| w1_snapshot_long_ar | agg | 256 | 1.35 | 188.89 | 256 / 256 | 200.87 | 24.68 | 6.49 | 336.59 | 1.35 | -0.00 | 256/256 | 1.31 |
| w2_k8_confirm_long_ar | agg | 512 | 5.5 | 90.87 | 512 / 512 | 108.81 | 23.09 | 11.90 | 2575.30 | 5.60 | 0.41 | 512/512 | 5.03 |
| w2_k8_confirm_long_ar_pd | pd | 512 | 5.5 | 90.87 | 512 / 512 | 24943.52 | 22.12 | 35.63 | 2080.03 | 4.35 | 1.63 | 153/512 | 1.21 |
| w2_k8_confirm_long_sd | agg | 512 | 5.5 | 90.87 | 512 / 512 | 256.53 | 20.08 | 10.45 | 2656.66 | 5.71 | 0.25 | 512/512 | 5.19 |
| w2_k8_confirm_long_sd | dynamic | 512 | 5.5 | 90.87 | 512 / 512 | 19138.70 | 30.19 | 28.67 | 2199.41 | 4.55 | 1.45 | 6/512 | 0.05 |
| w2_k8_confirm_long_sd | pd | 512 | 5.5 | 90.87 | 512 / 512 | 3354.29 | 22.29 | 13.14 | 2573.25 | 5.37 | 0.53 | 512/512 | 5.03 |
