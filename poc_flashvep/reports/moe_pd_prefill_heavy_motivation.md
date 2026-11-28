# H200 Qwen3-30B-A3B의 Prefill-heavy PD Motivation

모델은 Qwen3-30B-A3B BF16이다. Native 1P/1D는 각 GPU에 독립된 모델 복제본을 두고 NIXL로 Prefix KV를 전달한다. 요청 도착은 고정 seed의 open-loop Poisson이며, 측정 구간은 첫/마지막 예정 도착에서 양쪽 `min(2초, 도착 구간의 10%)`를 제외한 중앙 구간이다. Prompt 완료율과 커널·SM·대기 추정은 이 구간을 사용한다. 아래 finite req/s는 첫 도착부터 마지막 완료까지의 평균이다.

## P와 D 독립 서비스 보정

P는 높은 offered load의 독립 cohort에서 실제 KV를 생성하고 내부 first-token을 반환한다. 실행마다 P 토큰 처리율 최댓값을 부하 설정에 사용했다. 이 P-only HTTP probe는 별도 NIXL 소비자를 포함하지 않는다. D는 P가 미리 생성한 유효 KV를 NIXL로 불러오고 fixed output을 생성한다. D req/s는 제출부터 각 batch의 마지막 token까지이며 KV import 비용이 포함된다. 두 값은 유한 cohort 기준이며 P 포화 및 지속 가능 처리량은 별도 검증이 필요하다.

| P 실행 | Input | B | QPS | OK | Finite req/s | Finite in tok/s | ROI in tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pcal-b16384/online/p16k | 16384 | 16384 | 12 | 24/24 | 2.57 | 42134 | 38969 |
| pcal-b16384/online/p24k | 24576 | 16384 | 8 | 24/24 | 1.39 | 34219 | 29227 |
| pcal-b16384/online/p32k | 32752 | 16384 | 8 | 24/24 | 0.88 | 28852 | 25967 |
| pcal-b16384/online/p4k | 4096 | 16384 | 32 | 24/24 | 14.70 | 60230 | 64948 |
| pcal-b16384/online/p8k | 8192 | 16384 | 24 | 24/24 | 6.54 | 53573 | 58453 |
| pcal-b16384/online/pnatural | 23 lengths (8360–23204) | 16384 | 20 | 24/24 | 2.85 | 38670 | 30962 |
| pcal-b8192/online/p16k | 16384 | 8192 | 12 | 24/24 | 2.48 | 40667 | 38969 |
| pcal-b8192/online/p4k | 4096 | 8192 | 32 | 24/24 | 14.49 | 59366 | 58453 |
| pcal-b8192/online/p8k | 8192 | 8192 | 24 | 24/24 | 6.35 | 51991 | 48711 |

| D 실행 | Input/Output | Batch × 반복 | Decode SLO | Finite req/s | TPOT p95 ms | ITL p99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| pd-sweep/online/d16k_decode_calibration.json | 16384/64 | 1 × 3 | 3/3 | 2.16 | 3.84 | 4.50 |
| pd-sweep/online/d16k_decode_calibration.json | 16384/64 | 4 × 3 | 12/12 | 3.98 | 6.06 | 11.25 |
| pd-sweep/online/d16k_decode_calibration.json | 16384/64 | 8 × 3 | 24/24 | 4.91 | 9.72 | 15.98 |
| pd-sweep/online/d16k_decode_calibration.json | 16384/64 | 16 × 3 | 35/48 | 5.48 | 13.95 | 29.92 |

## Native PD operating region

P의 `capacity`는 scheduler가 게시한 실행 용량 대기이고, `deferred`에는 전송·blocked 상태 등이 포함될 수 있다. 수치는 관측 표본의 시간 가중 평균이다. P compute-ready event와 P를 되막는 D transfer credit을 직접 식별하지 못한 경우 그 조건은 미확인으로 남긴다. NIXL byte와 sampler 증거는 요약 JSON에서 각각 확인할 수 있다. Decode SLO는 각 요청의 TPOT ≤33 ms 및 모든 관측 ITL ≤34 ms를 사용한다. SSE 이벤트로 여러 token이 함께 들어온 횟수는 요약 JSON에 기록했다. 실행 이름 `natural_*`의 입력은 원래 문서를 사용하고 출력은 Fixed16이다.

| Native PD 실행 | Input/Output | QPS | OK | P/D SM% | P cap./deferred 대기 평균 | D cap. 최대 | P ROI / 최선 독립 P | Decode SLO | 증거 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pd-observer/online/main_16k_clean_after | 16384/16 | 3.215 | 128/128 | 94.96/8.21 | 13.92/0.00 | 0 | 95.7% | 128/128 | MEASURED_ONLINE |
| pd-observer/online/main_16k_clean_before | 16384/16 | 3.215 | 128/128 | 94.71/8.07 | 13.79/0.00 | 0 | 95.7% | 128/128 | MEASURED_ONLINE |
| pd-observer/online/main_16k_profile | 16384/16 | 3.215 | 128/128 | 95.10/8.16 | 14.06/0.00 | 0 | 94.6% | 128/128 | DIAGNOSTIC |
| pd-observer/online/matched_high | 16384/16 | 3.215 | 64/64 | 91.21/7.91 | 5.14/0.00 | 0 | 90.6% | 64/64 | MEASURED_ONLINE |
| pd-observer/online/matched_natural | 23 lengths (8360–23204)/16 | 2.283 | 24/24 | 83.34/8.25 | 0.16/0.00 | 0 | 99.3% | 22/24 | MEASURED_ONLINE |
| pd-observer/online/matched_near | 16384/16 | 2.314 | 64/64 | 85.68/7.28 | 1.01/0.00 | 0 | 85.2% | 64/64 | MEASURED_ONLINE |
| pd-observer/online/natural_eos | 23 lengths (8360–23204)/128 | 1.8 | 24/24 | 56.93/12.66 | 0.12/0.00 | 0 | — | 19/24 | MEASURED_ONLINE |
| pd-observer/online/prime_16k | 16384/16 | 3.215 | 24/24 | 75.23/6.30 | 0.14/0.00 | 0 | 80.5% | 24/24 | MEASURED_ONLINE |
| pd-observer/online/steady_16k | 16384/16 | 2.314 | 128/128 | 85.73/7.28 | 0.70/0.00 | 0 | 86.9% | 128/128 | MEASURED_ONLINE |
| pd-observer/online/stress_16k | 16384/16 | 3.601 | 128/128 | 95.92/8.44 | 17.70/0.00 | 0 | 96.6% | 128/128 | MEASURED_ONLINE |
| pd-observer-light/online/light_16k_clean_after | 16384/16 | 3.215 | 64/64 | 90.93/7.61 | 5.33/0.00 | 0 | 90.6% | 64/64 | MEASURED_ONLINE |
| pd-observer-light/online/light_16k_clean_before | 16384/16 | 3.215 | 64/64 | 91.18/7.90 | 5.11/0.00 | 0 | 90.6% | 64/64 | MEASURED_ONLINE |
| pd-observer-light/online/light_16k_profile | 16384/16 | 3.215 | 63/64 | 90.89/8.03 | 4.64/0.00 | 0 | 90.6% | 63/64 | DIAGNOSTIC |
| pd-observer-light/online/prime_16k | 16384/16 | 3.215 | 24/24 | 77.50/5.87 | 0.06/0.00 | 0 | 80.5% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/moe_smoke | 8192/16 | 3.924 | 8/8 | 32.22/6.48 | 0.00/0.00 | 0 | 37.2% | 8/8 | MEASURED_ONLINE |
| pd-sweep/online/moe_smoke_aa | 8192/16 | 3.924 | 8/8 | 32.71/6.87 | 0.00/0.00 | 0 | 37.2% | 6/8 | MEASURED_ONLINE |
| pd-sweep/online/natural_100pct | 23 lengths (8360–23204)/16 | 2.853 | 24/24 | 87.45/7.93 | 0.96/0.00 | 0 | 98.5% | 20/24 | MEASURED_ONLINE |
| pd-sweep/online/natural_110pct | 23 lengths (8360–23204)/16 | 3.138 | 24/24 | 88.72/7.31 | 1.58/0.00 | 0 | 104.1% | 22/24 | MEASURED_ONLINE |
| pd-sweep/online/natural_80pct | 23 lengths (8360–23204)/16 | 2.283 | 24/24 | 84.13/7.97 | 0.22/0.00 | 0 | 99.3% | 21/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_100pct | 16384/16 | 2.572 | 24/24 | 66.92/5.95 | 0.07/0.00 | 0 | 69.4% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_110pct | 16384/16 | 2.829 | 24/24 | 71.62/6.20 | 0.22/0.00 | 0 | 70.9% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_125pct | 16384/16 | 3.215 | 24/24 | 76.28/6.27 | 0.03/0.00 | 0 | 80.5% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_60pct | 16384/16 | 1.543 | 24/24 | 41.56/3.71 | 0.00/0.00 | 0 | 44.6% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_80pct | 16384/16 | 2.057 | 24/24 | 57.09/5.02 | 0.05/0.00 | 0 | 59.5% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_90pct | 16384/16 | 2.314 | 24/24 | 62.65/5.60 | 0.00/0.00 | 0 | 66.9% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_o128_80pct | 16384/128 | 2.057 | 24/24 | 55.34/34.57 | 0.05/0.00 | 0 | 59.5% | 4/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_o32_80pct | 16384/32 | 2.057 | 24/24 | 57.34/10.81 | 0.11/0.00 | 0 | 59.5% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p16k_o64_80pct | 16384/64 | 2.057 | 24/24 | 55.51/18.91 | 0.05/0.00 | 0 | 59.5% | 10/24 | MEASURED_ONLINE |
| pd-sweep/online/p24k_110pct | 24576/16 | 1.532 | 24/24 | 71.65/3.65 | 0.20/0.00 | 0 | 70.9% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p24k_80pct | 24576/16 | 1.114 | 24/24 | 58.09/3.04 | 0.03/0.00 | 0 | 57.8% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p32k_110pct | 32752/16 | 0.969 | 24/24 | 73.44/2.60 | 0.13/0.00 | 0 | 77.3% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p32k_80pct | 32752/16 | 0.705 | 24/24 | 59.17/2.06 | 0.00/0.00 | 0 | 60.7% | 24/24 | MEASURED_ONLINE |
| pd-sweep/online/p4k_110pct | 4096/16 | 16.175 | 24/24 | 61.58/17.99 | 0.00/0.00 | 0 | 81.8% | 16/24 | MEASURED_ONLINE |
| pd-sweep/online/p4k_80pct | 4096/16 | 11.764 | 24/24 | 53.59/18.29 | 0.00/0.00 | 0 | 59.5% | 12/24 | MEASURED_ONLINE |
| pd-sweep/online/p8k_110pct | 8192/16 | 7.194 | 24/24 | 68.99/13.74 | 0.00/0.00 | 0 | 70.9% | 19/24 | MEASURED_ONLINE |
| pd-sweep/online/p8k_80pct | 8192/16 | 5.232 | 24/24 | 50.64/10.73 | 0.00/0.00 | 0 | 59.5% | 15/24 | MEASURED_ONLINE |

## 저부하 대조와 Offered Overload

독립 P reference는 2.572 req/s였다. 각 cohort는 유한하며, 완료율은 마지막 요청의 drain을 포함한다. 지속 가능 처리량은 추가 검증이 필요하다.

| 실행 | Offered / realized arrival req/s | Finite 완료 req/s | P cap. 대기 평균/최대 | TTFT p95 ms | Decode SLO |
| --- | --- | --- | --- | --- | --- |
| steady_16k | 2.314/2.253 | 2.235 | 0.702/5 | 2473.38 | 128/128 |
| stress_16k | 3.601/3.507 | 2.488 | 17.701/33 | 14705.65 | 128/128 |

## 동일 구간 CUPTI 계측과 D Idle

Kernel-only CUPTI의 worker clock affine alignment, record integrity, ROI coverage를 검사했다. 같은 prompt SHA·load·configuration·output token sequence의 Clean–Profile–Clean에서 TTFT p95, TPOT p95, ITL p99 및 완료 throughput의 세 쌍 최대 절대 변화가 5% 이하일 때 `TRACE_ANALYSIS`를 부여한다. CUPTI kernel-idle은 NIXL DMA, engine readiness 또는 물리적으로 사용할 수 있는 작업 시간을 확정하지 않는다. Proxy-free는 실제 D HTTP 제출부터 응답 종료까지의 interval을 뺀다. P waiting 조건은 표본을 이전 값으로 유지한 추정이며 양 끝에서 window가 잘릴 수 있다.

| 프로파일 | Observer 최대 변화 | 기록/ROI | P/D kernel busy | P kernel ∩ D idle | P kernel ∩ D idle & proxy-free | 증거 |
| --- | --- | --- | --- | --- | --- | --- |
| pd-observer/online/main_16k_profile | FAIL / 74.94% | False/True | 96.8%/— | — | — | DIAGNOSTIC |
| pd-observer-light/online/light_16k_profile | FAIL / 39.96% | True/True | 92.7%/15.6% | 77.8% | — | DIAGNOSTIC |

`pd-observer/online/main_16k_profile` · DIAGNOSTIC

원본 계측 상태 `D0 incomplete record/ROI coverage: 513792 dropped, 0 invalid, collector status -5`.

NIXL READ cohort join 128/128, 128개 operation. 전체 계정 완료 True. READ 가능 구간 union 35.5%. D worker KV-ready까지 첫 post 기준 p95 202.06 ms. READY witness는 consumer worker의 반환으로 기록했으며 실제 DMA에는 host enclosure를 적용했다.

`pd-observer-light/online/light_16k_profile` · DIAGNOSTIC

| D idle 범주 | Windows | ROI 시간 | p50/p95/max | ≥50/100/250/500ms |
| --- | --- | --- | --- | --- |
| D kernel idle | 426162 | 84.4% | 0.096 µs / 0.384 µs / 1145.64 ms | 36/32/27/5 |

같은 15.447초 중앙 구간에서 P와 D 커널이 동시에 실행된 비율은 14.9%이었다.

실패 요청이 포함되어 전체 request lifecycle, proxy-free·P-backlog 조건부 window, Decode deadline 및 사용 가능한 작업 시간은 확인할 수 없다.
이 epoch에는 NIXL READ 계측이 없다.

D 제출 전 실패 1건. 세 arm 모두 성공한 63건 중 전체 출력 토큰이 일치한 요청은 63건이었다.

## Motivation Gate 상태

| 계측 실행 | P busy ≥80% | D busy ≤30% | P rate ≥85% | P sampled backlog | D cap. 대기 없음 | Decode ≥95% | Observer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pd-observer/online/main_16k_profile | 충족 | 미확인 | 충족 | 충족 | 충족 | 충족 | 미충족 |
| pd-observer-light/online/light_16k_profile | 충족 | 충족 | 충족 | 충족 | 충족 | 충족 | 미충족 |

P-ready backlog와 P가 받는 D admission·transfer-credit의 영향은 직접 측정한 근거가 필요하다. D가 추가 작업을 안전하게 완료한 시간은 별도의 물리·온라인 실험에 해당한다.

![native_pd_operating_grid.svg](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/native_pd_operating_grid.svg)

![joint_idle_2.svg](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/joint_idle_2.svg)

[요약 JSON 및 원시 자료 SHA-256](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/native_motivation.json)

`python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.motivation --raw-root ../h200_moe_idle_runs --out poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results/motivation --reports poc_flashvep/reports`
