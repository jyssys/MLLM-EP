# PD + Prefill Acceleration: Critical Path와 전송 비용

## 시간 경계

TTFT는 예정된 도착 시각부터 Client가 첫 Token ID를 받은 시각까지다. 이 PD Client는 P 응답에 포함된 내부 Sample을 버린다. KV Descriptor를 D에 전달한 뒤 첫 D Token을 반환한다. 따라서 이 구성의 초기 KV Handoff는 TTFT 안에 있다. P가 첫 Client Token을 먼저 보내는 다른 Runtime에는 이 경계를 적용하지 않는다.

P HTTP 구간은 P 요청 제출부터 KV Descriptor를 파싱할 때까지다. 대기, Prefill, 실행 준비, 응답을 포함한다. D 제출부터 첫 Token까지는 Admission과 KV 준비를 포함한다. Prometheus의 엔진 측 Queue/Prefill Histogram과 호스트 HTTP 구간은 다른 측정값이다. 이들을 더해 GPU 실행시간으로 해석하지 않는다.

NIXL의 `xferDuration`, `postDuration`, `totalBytes`, `descCount`는 [커넥터 Telemetry](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py)다. 두 시간은 서로 배타적인 CUDA 구간이 아니다. 합하거나 빼서 DMA 시간을 추정하지 않는다. NVLink Counter는 장치별 누적 Payload의 차이다. 각 요청의 전송 구간이나 링크 경합의 원인을 분리하지 않는다.

## Dense: APC를 끈 16K/16 기준선

`MEASURED_ONLINE_SCREEN` · GPU2=P, GPU3=D · Qwen3-8B · vLLM 0.26 · Nominal 3 req/s, Realized 2.4098 req/s · 32/32 완료 · 1 Start.

| 경계 | 평균 ms / 완료 요청 |
|---|---:|
| 예정 도착 → Client 송신 | 0.939 |
| Client 송신 → P HTTP 제출 | 2.787 |
| P HTTP 제출 → P 응답 준비 | 2,090.051 |
| P 응답 준비 → D HTTP 제출 | 1.919 |
| D HTTP 제출 → 첫 Token | 188.947 |
| 전체 TTFT | 2,284.643 |

동일 실행에서 엔진의 P Queue 평균은 1,141.762 ms였다. P Prefill Histogram 평균은 780.421 ms였다. 이 값은 GPU-exclusive Attention/GEMM 시간이 아니다. 이 측정에서 TTFT의 큰 구간은 P HTTP였다. D에서 측정한 전송만으로 P의 대기 원인을 설명할 수는 없다.

`TRACE_ANALYSIS` · D NIXL은 32회에 걸쳐 2.25 GiB/회를 보고했다. 평균 Descriptor 수는 27,672.75개였다. 평균 `xferDuration`은 117.453 ms, 평균 `postDuration`은 102.570 ms였다. Descriptor를 처리하는 비용을 구분할 이유가 있지만, 이 관측만으로 인과관계를 확정할 수는 없다.

`STRUCTURAL_ACCOUNTING` · Qwen3-8B의 BF16 KV는 Token당 36 Layer × 8 KV Head × 128 Head Dim × K/V 2개 × 2 B = 147,456 B다. 16,384 Token에 해당하는 용량은 2,415,919,104 B다. 이는 이 실행의 전송량과 일치한다. 페이지 저장을 포함한 전송량의 확인이며 GPU 실행시간의 추정이 아니다.

### Native vLLM 0.32의 Layout 대조

`MEASURED_ONLINE_SCREEN`, Full-token 정합성 미통과. 같은 GPU2–3, BF16, KV 24 GiB/GPU, Block16, 16K/16, 32/32개 완료. `LBHNC`와 `BLHNC` 모두 엔진 로그에서 실제로 확인했다. NVLink Counter는 두 Warmup을 포함한다. NIXL 평균은 측정 요청만 사용한다.

| APC | Layout | Payload / Pull (MiB) | D NVLink RX (KiB) | Descriptor / Pull | NIXL Post (ms) | TTFT p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| OFF | LBHNC | 2,304.000 | 80,216,066 | 24,253.875 | 90.291 | 3,560.37 |
| OFF | BLHNC | 2,304.000 | 80,216,065 | 36,864.000 | 126.072 | 3,647.46 |
| ON | LBHNC | 397.125 | 15,962,111 | 47.250 | 0.740 | 445.52 |
| ON | BLHNC | 397.125 | 15,962,110 | 6,354.000 | 17.992 | 495.64 |

이 조건에서 Layout 변경은 Wire Payload를 줄이지 않았다. `BLHNC`는 `LBHNC`보다 Descriptor 수와 Post 시간이 늘었다. OFF Layout 간 정확한 Token 일치는 29/32, ON 간 일치는 30/32였다. 따라서 차이를 재현된 성능 우위로 일반화하지 않는다. 동일 Payload에서 구조가 등록 비용을 바꿀 수 있다는 후보를 검증했다. 이 결과만으로 메모리 레이아웃 X가 모든 Backend에서 불리하다고 판단하지 않는다.

### Native Page Size 대조

`MEASURED_ONLINE_SCREEN` · vLLM 0.32, LBHNC, 동일한 16K/16 Trace, 24 GiB KV/GPU. Page Size만 16→128로 바꿨다. 두 Page Size의 실제 GPU Pool 할당은 엔진 로그에 있다. 모든 셀은 각각 32/32를 완료했다.

| APC | 지표 | Page16 → Page128 |
|---|---|---:|
| OFF | NIXL Payload (MiB/pull) | 2,304.000 → 2,304.000 |
| OFF | Descriptor/pull | 24,253.875 → 3,085.875 |
| OFF | NIXL Post / Xfer 평균 (ms) | 90.291 / 102.536 → 11.388 / 19.460 |
| OFF | TTFT p95 (ms) | 3,560.37 → 3,144.28 |
| ON | NIXL Payload (MiB/pull) | 397.125 → 401.625 |
| ON | Descriptor/pull | 47.250 → 45.000 |
| ON | TTFT p95 (ms) | 445.52 → 409.55 |
| ON | TBT p99 / TPOT p95 (ms) | 19.91 / 7.29 → 16.36 / 6.47 |

OFF의 두 설정은 출력 Token 29/32가 일치했다. ON의 두 설정은 32/32가 일치했다. ON에서 TTFT p95는 8.07% 줄었다. Joint Goodput은 2.416→2.419 req/s였다. 1 Start씩의 결과이며, 상대 Decode 5% Gate의 CI를 확정하지 못했다.

OFF의 측정에서는 동일한 물리 전송량에 대해 등록 비용이 작아졌다. 동시에 P HTTP 평균도 2,155.62→1,905.76 ms로 줄었다. 따라서 TTFT 감소를 모두 Descriptor 감소에 배분하지 않는다. Page Size는 KV 배치 및 Attention 실행에도 영향을 줄 수 있다. 이 개선은 공식 설정의 효과다. 신규 메커니즘은 아니다.

## Hybrid: 더 적은 전송량과 더 긴 Decode Tail이 공존했다

`MEASURED_ONLINE_SCREEN` · vLLM 0.32 · 동일 16,384/16 반복 Prefix · GPU0=P, GPU1=D · 첫 Paired Start · 각 Arm 32/32 완료 및 Full-token 비교 일치.

| 측정값 | PD APC OFF | PD APC ON |
|---|---:|---:|
| TTFT p95 (ms) | 2,268.62 | 348.95 |
| Emitter 제출 → 첫 Token p95 (ms) | 85.98 | 148.69 |
| NIXL Payload / Pull (MiB) | 577.125 | 65.625 |
| TBT p99 (ms) | 7.62 | 19.58 |
| 최대 양의 Token 간격 (ms) | 10.25 | 40.43 |
| Decode 통과 요청 | 32/32 | 31/32 |

`TRACE_ANALYSIS` · 외부 도착 시각은 같았다. D 제출 간격의 p05는 225.73→7.09 ms로 줄었다. APC ON에서 최대 40.43 ms 간격이 발생한 동안 다른 두 요청이 D 제출부터 첫 Token까지의 구간에 있었다. APC OFF의 최대 10.25 ms 간격에는 그러한 중첩이 없었다. KV 전송량이 줄었다는 사실과 D의 초기 Host 구간이 길어졌다는 사실은 양립한다.

이 중첩은 D 쪽 새 요청의 초기 처리와 Decode Tail 사이의 관련성을 보여 준다. 어느 GPU 커널, Stream Wait, 전송, Host 처리 또는 전달 단계가 40.43 ms를 유발했는지는 단일 호스트 Trace로 확정할 수 없다. 추가 비용을 전체 전송량 증가로 설명할 수는 없다. 실제 D 제출 간격은 Prefill 처리 결과이므로 Offered QPS와 동일하지 않다.

독립 3쌍에서 D 제출 간격 p05의 ON/OFF 비율은 0.0318 [95% CI 0.0307, 0.0329]였다. D 제출→첫 Token p95의 비율은 1.553 [1.164, 2.074]였다. P HTTP p95의 비율은 0.0855 [0.0756, 0.0967]였다. 세 ON 실행의 최대 간격은 39.66–41.28 ms였다. 각 최대 간격은 다른 두 요청의 D 제출→첫 Token 구간과 겹쳤다. 세 OFF 실행의 최대 간격에는 이 중첩이 없었다. 이 분석은 호스트 구간의 반복된 관련성을 보여 준다.

### 한 요소 대조: P OFF / D ON

같은 Trace에서 D에만 APC를 켰다. Native Handshake와 32/32개 출력 비교를 통과했다. D 로컬 Cache Hit는 523,776/524,823 Token이었다. NIXL은 32회, 65.625 MiB/회를 보고했다. 이는 P와 D 모두 ON일 때의 Payload와 같다.

D 제출 간격 p05는 224.55 ms였다. 두 역할 OFF의 범위 223–228 ms와 비슷했다. 두 역할 ON의 범위 7.07–7.34 ms와 달랐다. D-only의 TTFT p95는 2,250.78 ms, TBT p99는 9.10 ms, TPOT p95는 5.74 ms였다. 최대 양의 Token 간격은 29.51 ms였다. Decode는 32/32개가 통과했다.

이 대조는 D의 APC와 작은 Payload만으로 반복된 TBT Tail을 재현할 수 없음을 보여 준다. P 가속에 따라 D에 도착하는 시점도 달라졌다. Host Trace는 이 경로를 지지한다. GPU 커널과 Host Admission의 개별 인과 기여는 미확정이다.

### 한 요소 대조: D의 Sequence 상한 32 → 1

P와 D의 APC를 모두 켠 채 D의 Sequence 상한만 1로 낮췄다. P 상한은 32였다. 실제 동시 Decode Batch를 상한으로 대체하지 않았다. 요청 32/32개의 출력 Token이 일치했다. D에는 이전과 같이 32회, 65.625 MiB/pull이 전송됐다. D 제출 간격 p05는 7.27 ms였다.

TBT p99는 9.44 ms, TPOT p95는 5.87 ms였다. 최대 Token 간격은 11.46 ms였다. Decode 통과는 32/32였다. D 제출→첫 Token p95는 222.61 ms였다. TTFT p95는 상한 32의 세 실행에서 317.83–348.95 ms였고, 상한 1의 단일 실행에서 396.60 ms였다. Joint Goodput은 28.17 output token/s였다.

이 대조는 D의 동시 처리 정책으로 Tail을 줄일 수 있다는 증거다. 대신 TTFT가 늘었다. 단일 Start이므로 상대 5% 비열등성 또는 최적 Cap을 확정하지 않는다. GPU-exclusive 처리 비용이나 새 GPU 통신 방법의 이득도 아니다.

`NOT_MEASURED` · 이 관측만으로 GPU-exclusive 연산 비율이나 Decode-safe Idle Window는 입증하지 않았다. CPU Nsight Sampling 권한이 없었다. GPU Profile이 없거나 Clean/Profile/Clean 5% Gate를 확인하지 않은 구간은 Primary 연산 분해에 쓰지 않는다.

## PCP: 초기화와 KV 회수는 별도 결함이었다

`FAILED_EXECUTION` · vLLM 0.32 기본 PCP2 Producer는 MoE Warmup에서 `is_padding size mismatch, expected: 16384`로 종료됐다. 이 시점에는 Client 요청이나 NIXL 전송이 없었다. MoE Padding Skip을 끈 대조에서 서버가 시작했다.

`MEASURED_ONLINE_SCREEN` · Padding Skip만 끈 Native P1은 먼저 4K/16과 16K/16의 N8을 모두 완료했다. 이후 q10 셀에서 1/32만 완료했다. Producer KV 사용률은 99.9%였다. P에는 Running 요청이 없었고 31개가 대기했다. 이 지연을 Collective 경합으로 해석하지 않는다.

`CORRECTNESS_ONLY` · Producer PCP2/TP1/PP1/DP1/DCP1에서 실제 Handoff를 제공하는 Rank 0의 ACK 한 개를 완료 계약으로 삼았다. Rank 1의 자체 완료를 실제 ACK로 바꾸지 않았다. 이 좁은 Fix와 Padding Skip OFF를 사용한 감사 실행은 여섯 Trace의 144/144개를 완료했다. 16K Trace 두 셀은 각각 524,288 Prompt Token을 제공했다. 각 셀은 Producer의 414,240-token KV Pool보다 컸다. Trace 사이에 P KV가 0.0%로 돌아왔다. NIXL 실패와 만료는 보고되지 않았다.

별도의 Lifetime 감사에서 48개 요청의 HOLD와 RELEASE_ELIGIBLE이 48쌍 확인됐다. 누적 39,936개 논리 Block이 모두 대응됐다. 최대 동시 보유는 4,096개였다. 중복, 미대응, 미해제 Block 및 조기 재사용 Assertion은 없었다. Warmup 8개와 측정 요청 40개가 완료됐다. 감사 계측의 Timing은 성능 표에서 제외했다.

이 결과는 테스트한 코드 경로의 KV Lifetime 오류를 다룬다. PCP의 온라인 성능 이득, 다른 Parallelism 조합의 정합성, 또는 메커니즘의 새로운 연구 기여를 입증하지 않는다.

감사 계측을 끈 Nominal 5 req/s N32의 16K/16 Screen에서 P DP2 → P PCP2로 바꿨다. Engine P Prefill 평균은 269.39→198.80 ms였다. Engine P Queue 평균은 3.17→52.72 ms였다. P HTTP 평균은 339.34→343.71 ms였다. D 제출→첫 Token 평균은 146.49→159.39 ms였다. NIXL 평균 Transfer Telemetry는 71.69→82.65 ms였다. 동일한 논리 Queue라고 가정할 수 없다. 이 값들은 P의 요청별 작업 감소가 온라인 대기에 가려지는 경로와 양립한다.

이 대조는 PCP Collective와 KV 전송의 물리 경합을 분리하지 않았다. 수신 Telemetry와 NVLink 총량은 물리 경합이 언제 발생했는지 알려 주지 않는다. 출력 정합성도 통과하지 않았다. GPU-exclusive Prefill 가속이나 최종 Causal Effect로 쓰지 않는다.

같은 Clean P1에서 [NVLink 원시 Counter](../pd_prefill_acceleration_composability/pcp/evidence/P1_clean_start1/online5.nvlink.json)는 Warmup 4개와 측정 요청 32개를 포함한다. P의 GPU4와 GPU5 TX는 각각 92,319,570 KiB와 74,403,664 KiB였다. 두 값의 차이는 17,915,906 KiB였다. D의 GPU6과 GPU7 RX를 합한 값도 17,915,906 KiB였다. 이는 36 × 486 MiB와 Counter 반올림 범위에서 일치한다. D TX는 0이었다. Wire Payload 배치와 Rank 0 전송 경로를 뒷받침한다. Collective와 Handoff의 시간 중첩을 입증하지는 않는다.

### Native P0의 Page Size 대조

PCP를 끈 P0에서 Page Size를 16→128로 바꿨다. 16K/16의 Nominal 2와 5 req/s Trace에서 출력 Token은 각각 32/32 일치했다. TTFT p95는 각각 517.43→430.53 ms와 644.46→541.09 ms였다. 각 설정은 단일 Start였다.

Nominal 5에서 측정 요청의 NIXL Payload 합계는 두 설정에서 16,307,453,952 B였다. 평균 Descriptor 수는 22,038.75→2,279.81개였다. 평균 NIXL Transfer Telemetry는 83.10→12.22 ms, 평균 D 제출→첫 Token은 145.38→75.43 ms였다. TBT p99는 10.15→8.78 ms, TPOT p95는 3.46→3.52 ms였다. 두 설정에서 32/32개가 절대 Decode SLO를 통과했다.

이 대조는 Native Page Size 조정이 관측된 전송 비용의 상당 부분을 줄였음을 보여 준다. PCP를 켠 Page128과 독립 N3은 실행하지 않았다. 새로운 PCP 메커니즘의 우위나 전송 경합의 제거를 주장하지 않는다.

[PCP 원시 실행과 Runtime 대조](../pd_prefill_acceleration_composability/pcp/README.md).
