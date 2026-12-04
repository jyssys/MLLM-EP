# Native vLLM Salience FFN 및 Decode-idle 병렬화: 최종 판정

**Native vLLM에서 P의 실제 FFN 작업을 줄이고 D의 선행 Prefix를 연속 재사용했다. TTFT와 Joint Goodput은 개선됐다. 그러나 자연 출력에서 상대 TBT 보호 기준을 통과하지 못했다. 이번 조건에서 새 Multi-GPU Method는 GO가 아니다.**

| 독립 판정 | 결과 | 근거 |
|---|---|---|
| ML-side FFN 절감 | `GO_PHENOMENON_ONLY` | BM25와 Late9가 새 Held192 품질 기준을 통과했다. Native에서 실제 FFN 행을 줄였다. |
| D Idle의 추가 이득 | `NO_GO_INTERFERENCE` | 개선한 게시 정책은 같은 FFN 대비 TTFT p95를 19.5% 줄였다. 상대 TBT는 기준을 통과하지 못했다. |
| KAIROS/FluidPD보다 우수한 신규 Method | `HOLD_MORE_EVIDENCE` | Native Proxy는 실행했다. 공식 구현과의 우위는 검증하지 못했다. |

30B-A3B의 H100 32K/16에서 P:D Kernel Busy 98.36:7.94를 관측했다. Profiler의 Decode 지표 편차가 5%를 넘었다. 따라서 적격 90:10 재현은 아니다. Qwen3-8B에서는 Decode를 유지하면서 실제 Native D→P Prefix 재사용이 가능했다.

## 1. 자연 출력: 품질과 TTFT는 개선, 상대 TBT는 실패

### 개선한 게시 정책의 독립 재검증

최종 체크포인트만 게시하는 방식을 GPU 6–7, 0–1, 4–5에서 각각 한 번씩 독립 재검증했다. 각 시작 안에서 같은 GPU Pair와 정책을 사용했다. Arm 실행 순서는 바꿨다. Held192, 3.642 req/s, 같은 P cap 4 및 D Quantum 128이다.

| Method | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Joint req/s | Joint output tok/s | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공통 OFF | 2,725.36 | 6,997.33 | 6.860 | 14.114 | 2.281 | 19.224 | 573/576 |
| P-only BM25 Late9 | 2,041.42 | 4,909.53 | 6.948 | 15.475 | 3.264 | 29.153 | 573/576 |
| Late9 + 최종 Prefix만 게시 | 1,832.24 | 3,952.74 | 7.135 | 16.695 | 3.521 | 32.068 | 574/576 |

| 짝지은 비교 | TTFT p95 비율 [95% CI] | TPOT p95 비율 [95% CI] | TBT p99 비율 [95% CI] | Joint req/s 비율 [95% CI] |
|---|---|---|---|---|
| 최종 게시 / 공통 OFF | 0.565 [0.557, 0.574] | 1.040 [1.024, 1.058] | 1.183 [1.177, 1.189] | 1.544 [1.534, 1.556] |
| 최종 게시 / 같은 P-only | 0.805 [0.798, 0.812] | 1.027 [1.007, 1.052] | 1.082 [1.016, 1.151] | 1.079 [1.065, 1.093] |

P-only 대비 TTFT p95는 19.5% 감소했다. Joint req/s는 7.9% 증가했다. TBT p99는 공통 OFF보다 높았다. 같은 P-only 대비 TBT와 TPOT의 상대 CI 상한도 1.05보다 높았다. 574/576건이 절대 Decode를 통과했지만 상대 기준은 통과하지 못했다.

최종 게시 정책은 341/576건에서 349,184 Prefix Tokens를 재사용했다. 공통 OFF 및 같은 Late9 대비 F1 비열등성은 모든 시작에서 통과했다. 공통 OFF 대비 F1 변화는 +0.58, +0.72, +0.70%p였다. P-only 대비 CI 하한은 각각 −0.88, −0.98, −0.76%p였다. 같은 192개 Prompt 세트의 반복이다.

최종 게시와 기존 중간 게시의 N3는 다른 Pair 배치다. 두 N3의 수치를 직접 짝지어 기존 대비 효과로 계산하지 않았다. 게시 방식 간의 직접 차이는 같은 서버의 아래 대조와 [게시 정책 분석](pd_native_d_idle_parallelism_summary.md)에 기록했다.

### 최초 중간 게시 정책의 독립 재검증

Qwen3-8B BF16, H100 GPU 0–1, 1P/1D, Native vLLM 0.32.0+cu129, NIXL 1.4.1이다. LongBench v1 4개 Task를 각각 48건씩 사용했다. 기존 보정 및 Held80과 요청 ID 및 문서 해시가 겹치지 않는다. 3.642 req/s의 같은 도착 순서와 Greedy EOS를 사용했다. Arm마다 독립 서버 시작이 3회다. 공통 P in-flight 한도는 4다.

| Method | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Joint req/s | Joint output tok/s | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공통 Patch OFF | 2,750.35 | 7,200.18 | 6.828 | 13.787 | 2.249 | 18.419 | 574/576 |
| P-only BM25 Late9 | 2,057.86 | 5,004.40 | 6.918 | 14.384 | 3.221 | 29.510 | 573/576 |
| BM25 Late9 + D Prefix | 1,826.44 | 4,038.73 | 7.064 | 19.577 | 3.507 | 32.526 | 574/576 |

| 짝지은 비교 | TTFT p95 비율 [95% CI] | TPOT p95 비율 [95% CI] | TBT p99 비율 [95% CI] | Joint req/s 비율 [95% CI] |
|---|---|---|---|---|
| P-only / 공통 OFF | 0.695 [0.687, 0.703] | 1.013 [1.001, 1.026] | 1.049 [0.958, 1.139] | 1.432 [1.415, 1.450] |
| 결합 / 공통 OFF | 0.561 [0.555, 0.569] | 1.035 [1.021, 1.048] | 1.425 [1.339, 1.491] | 1.559 [1.550, 1.568] |
| 결합 / 같은 P-only | 0.807 [0.800, 0.812] | 1.021 [1.019, 1.024] | 1.362 [1.307, 1.407] | 1.089 [1.071, 1.104] |

결합은 공통 OFF 대비 TTFT p95 43.9% 감소, Joint req/s 55.9% 증가였다. 요청 기준 Goodput과 출력 Token 기준 Goodput을 구분했다. 자연 EOS 출력량은 Arm마다 다를 수 있다. 동일 출력량을 사용하는 Fixed16은 별도로 집계했다.

첫 시작의 예정 Arrival→P Submit p95는 공통 OFF 5,889.66ms, Late9 3,952.64ms, 결합 2,998.04ms였다. 같은 P cap의 앞쪽 Queue에서 큰 차이가 나타났다. D Submit→첫 출력 p95는 각각 129.60, 154.58, 115.07ms였다. 이 값은 Host 경계다. 개별 Stage의 p95를 합산해 TTFT p95를 만들지 않는다.

모든 Arm이 절대 Decode 통과율 95%를 넘었다. 결합의 상대 TBT p99 CI 하한은 두 기준선 대비 모두 1.05보다 높았다. P-only의 점추정은 1.05보다 작지만 CI 상한이 1.05보다 높았다. 따라서 자연 출력에서 상대 Decode 보호를 입증한 후보는 없다.

공통 OFF 대비 결합의 F1 변화는 시작별 +0.46, +0.49, +0.70%p였다. 각 시작에서 사전 정의한 비열등성 기준을 통과했다. 첫 시작 F1은 48.78% → 49.24%, 짝지은 CI는 [−0.63, +1.89]%p였다. 같은 Late9 정책끼리 일치한 Greedy 출력은 189/192, 187/192, 186/192건이다. 128→1,024 Prefix의 주소 검사 대조 8/8건과 자연 출력의 결과를 구분한다. 자연 출력에서 항상 Token이 동일하다고 입증하지 못했다. [품질 상세](pd_native_salience_ffn_quality_summary.md)

## 2. 실제 Native 실행과 원인

- **실행 구조.** 별도 Serving Engine을 사용하지 않았다. Native Scheduler, Continuous Batching, Paged KV, NIXL, HTTP, CUDA Graph를 유지했다. Worker가 보호 행을 모으고 Native MLP에 전달한다. 모든 Prompt Token과 Attention, RoPE, KV Entry는 유지한다. 생략하는 것은 선택한 후기 FFN의 잔차 갱신이다.
- **Salience 선택.** 검증한 정책은 BM25, 약 50% 보호, 마지막 9개 FFN이다. 오프라인 BM25는 요청당 평균 6.10ms, 0.6B 및 1.7B Look-ahead는 309.36ms와 346.07ms였다. 해당 Held192에서 Look-ahead가 BM25보다 높은 F1을 내지 못했다. Late12는 F1 변화 −0.87%p [−3.76, +1.95]였으므로 비열등성을 입증하지 못했다. 더 공격적인 비율을 최적이라고 주장하지 않는다.
- **연속 실행.** D는 이미 도착해 P Queue에 있는 요청만 준비한다. 128 Token 체크포인트를 먼저 게시한다. Native APC 블록으로 같은 요청을 최대 1,024 Token까지 이어서 실행한다. P는 유효한 Prefix만 NIXL로 가져온다. P는 준비를 기다리지 않는다. 3회에서 370/576건이 335,872 Token을 실제 재사용했다. 검증된 Resume은 327건이다. 나머지 206건은 D Prefix 재사용 없이 처리했다.
- **장시간 실행 한계.** 256건에서 중간 게시의 대체 Descriptor가 Front-end의 보수적인 Pin 예산을 소모했다. 후반 128건에서는 요청당 128 Tokens만 재사용했다. 최종 체크포인트만 게시하자 총 재사용량이 140,416 → 256,000 Tokens였다. TTFT p95는 49.07 → 46.85초였고 Decode는 둘 다 255/256건이었다. 각 정책의 독립 시작 1회다. Native HBM 누수를 확인한 것은 아니다.
- **게시 비용 대조.** 별도 Natural 시작에서 최종 체크포인트만 게시하자 보조 RPC 수는 246 → 125회, TBT p99는 22.90 → 14.83ms였다. 합계 재사용량은 116,096 → 116,736 Tokens로 비슷했다. 모든 보조 Step의 최대 청크는 128 Tokens로 유지했다. 이 대조는 게시 정책이 지연에 영향을 줄 수 있음을 보여준다. GPU Kernel, Connector, Host 이벤트 중 어느 비용이 Tail을 지배하는지는 분리하지 못했다.
- **비용 회계.** 512 Token 진단에서 D가 계산한 64,896개 행 중 63,104개를 P가 재사용했다. P의 구조적 FLOP은 9.85% 감소했다. 사용되지 않은 1,792개 행을 포함한 P+D 구조적 FLOP은 7.44% 감소했다. 토큰 수만으로 계산한 값이 아니다. GPU 시간, 통신 비용 또는 실측 Online 속도와 다르다.
- **정합성 실패와 수정.** 최초 Patch의 CUDA Graph는 작은 D Chunk에서 입력 주소 검사를 위반했다. 후속 Node가 재사용하던 FFN 임시 Tensor를 호출자 소유 Buffer로 바꿨다. 별도 대조에서 여러 보조 작업이 한 Step에 선택되는 문제를 재현했다. Scheduler에서 한 Step의 보조 요청을 한 건으로 제한했다. 수정 전 성능과 수정 후 성능은 합치지 않았다.
- **Decode Tail 원인.** Inline BM25의 CPU 계산을 Client 전달 루프와 분리하자 절대 SLO 위반이 줄었다. 따라서 Client 간섭은 원인 중 하나다. 수정한 결합의 Natural 첫 시작에서는 상위 1%에 해당하는 양의 TBT 간격 15개 중 0개가 보조 HTTP 구간과 겹쳤다. 세 Arm의 요청별 출력 개수를 고정한 별도 실행에서도 총 1,766개 토큰을 생성했다. TBT p99는 공통 OFF 13.49ms, P-only 16.05ms, 결합 18.57ms였다. 생성량 차이만으로는 Tail을 설명할 수 없다. 이 관측은 잔여 Tail의 GPU-level 원인을 확정하지 않는다. 별도의 512 Token 체크포인트도 상대 TBT 기준을 회복하지 못했다.

[원인과 Runtime 대조](pd_native_salience_ffn_runtime_summary.md) · [Resume 및 실제 행 회계](pd_native_d_idle_parallelism_summary.md) · [P/D Kernel 진단](pd_native_h100_prefill_heavy_discovery_summary.md)

## 3. 강한 대조와 범위

### 동일 출력, 16,384/16

Qwen3-8B BF16, Native vLLM 0.32.0+cu129, 4.009 req/s, 128개 Cold Prompt다. PD는 GPU 6–7의 독립 시작 3회다. Agg는 같은 Trace를 GPU 4–5에서 실행한 Screening 1회다. GPU Pair가 다르므로 Agg 대 PD의 짝지은 CI는 계산하지 않았다.

| Method | Runtime | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Joint Goodput (req/s) | 품질 | 전체 Work 감소 | D Idle 사용 | 판정 |
|---|---|---:|---:|---:|---:|---|---|---|---|
| Native Agg DP2, B512 | 원본 vLLM | 7,737.89 | 18.522 | 22.215 | 1.306 | Fixed16, 품질 평가 아님 | — | — | 절대 SLO 128/128 |
| Agg DP2 B512 + Late9 | 수정 vLLM | 6,721.48 | 17.177 | 22.119 | 1.667 | Fixed16 | FFN 행 감소 | — | 절대 SLO 128/128 |
| Native PD | 원본 vLLM | 30,328.82 | 6.088 | 8.070 | 0.231 | Fixed16 | — | — | 절대 SLO 383/384 |
| PD Patch OFF | 수정 vLLM | 31,013.28 | 5.810 | 7.984 | 0.228 | Fixed16 | — | — | 공통 정책 대조 |
| PD + Late9 | 수정 vLLM | 27,004.37 | 5.706 | 8.037 | 0.283 | Held192는 §1 | 구조적 감소 | — | Fixed16 상대·절대 Decode 통과 |
| PD + Exact D Prefix | 수정 vLLM | 29,012.01 | 6.068 | 8.008 | 0.242 | 정합성 대조 8/8 | 이동만 확인 | 369/384 | 상대 TPOT 미입증 |
| PD + Late9 + D Prefix | 수정 vLLM | 25,147.98 | 5.996 | 8.070 | 0.310 | Held192는 §1 | 별도 계측 7.44% | 369/384 | 절대 384/384, 상대 TPOT 미입증 |

결합 / Stock의 TTFT p95 비율은 0.829 [0.827, 0.831]이었다. Joint req/s 비율은 1.344 [1.312, 1.388]이었다. TBT p99 비율은 1.000 [0.993, 1.008]이었다. TPOT p95 비율은 0.991 [0.894, 1.087]이었다. TPOT 점추정이 1 미만이어도 비열등성 상한을 통과하지 못했다. 결합 / Late9의 TTFT p95 비율은 0.931 [0.928, 0.935]였다. Joint req/s 비율은 1.095 [1.093, 1.096]이었다. 이 고정 부하의 D 추가 이득은 15%보다 작았다.

Late9 P-only / Stock은 TTFT p95 비율 0.890 [0.885, 0.894], Joint req/s 비율 1.228 [1.197, 1.270]이었다. TBT p99와 TPOT p95 비율의 CI 상한은 0.998, 0.988이었다. 이 결과는 P-only가 Fixed16에서 실측 이득을 낼 수 있음을 뒷받침한다. 자연 출력의 상대 TBT 기준을 통과했다는 뜻은 아니다.

공통 Patch OFF는 Stock보다 TTFT p95가 2.26% 높았다. 짝지은 비율은 1.023 [1.017, 1.028]이었다. 이 Arm은 P in-flight 한도와 양방향 Connector 준비가 포함된다. 따라서 전체 차이를 Patch의 코드 오버헤드로 해석하지 않는다.

동일 Natural Trace의 별도 순수 Patch OFF/Stock 비교에서 TTFT p95 비율은 0.997 [0.992, 1.001]이었다. Joint req/s 비율은 1.000 [0.999, 1.002]이었다. TTFT 오버헤드는 확인하지 못했다. TBT p99 비율은 1.018 [0.899, 1.130]이었다. 순수 OFF에서도 TBT 상대 비열등성은 확정하지 못했다. 서로 다른 GPU Pair의 수치는 각 짝 안에서만 비교했다.

Agg의 B128 대조에서는 TBT p99가 9.615ms로 낮아졌다. TTFT p95는 37,529.54ms, Joint Goodput은 0.169 req/s였다. B512는 절대 SLO에서 좋은 대조지만 Stock PD의 상대 Decode Tail을 유지하지 않았다. 자연 부하의 Agg B512 Screening에서도 Full의 TTFT p95 1,242.17ms와 Joint 3.567 req/s는 더 좋았다. TBT p99는 25.030ms였다. Decode 통과는 188/192건이었다. 동일 Trace의 별도 Pair에서 얻은 값이므로 상대 판정의 짝지은 증거는 아니다.

낮은 Offered 2.005 req/s에서도 같은 Fixed16 128건을 실행했다. 공통 OFF / Late9 / 결합의 TTFT p95는 각각 5,345.67 / 3,545.06 / 3,198.19ms였다. Joint req/s는 1.777 / 1.969 / 1.970이었다. 결합은 40/128건에 D Prefix를 재사용했다. TBT p99는 8.096ms, TPOT p95는 5.768ms였다. 포화점보다 Queue 이득은 작았다. 같은 Late9 대비 Joint Goodput 추가 이득은 이 실행에서 거의 없었다. 독립 시작 한 번의 Screening이다.

### KAIROS 및 FluidPD 실행 범위

[KAIROS](https://arxiv.org/html/2607.02043v1) 원본은 vLLM 0.18.1을 썼다. 연결된 공식 저장소는 공개 clone 및 API에서 404였다. [FluidPD](https://arxiv.org/html/2610.06917v2) v2는 SGLang 0.5.4를 썼다. 실행 가능한 공식 코드를 확보하지 못했다. 원문의 FluidRole은 각 역할에 Worker 하나를 남긴다. 1P/1D에서 그대로 실행할 수 없다.

두 계열의 핵심 동작에 대응하는 Native vLLM Proxy를 실제로 실행했다. KAIROS-style은 대기를 예측하여 요청 전체를 D에서 처리한다. FluidToken-style은 P가 보낸 Prefix KV를 사용하여 D가 Suffix를 이어서 계산한다. 논문의 공식 재현으로 표시하지 않는다. 사용자 모델, GPU 수, 입력과 출력 조건에서 측정했다. 논문에 제시된 Speedup을 아래 수치에 섞지 않았다.

4.6572 req/s의 정합성 확인 Proxy Screening에서 Native TTFT p95는 17.32초였다. KAIROS-style은 7/64건을 실제 이전하여 13.95초였다. TBT p99는 7.95 → 21.24ms로 악화됐다. FluidToken-style은 1/64건을 이동했다. TTFT p95는 17.39초, TBT p99는 8.06ms였다. [Proxy별 저·중·고 부하와 실패 기록](pd_kairos_fluidpd_reproduction_summary.md)

| Method | Runtime | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Joint Goodput (req/s) | 품질 | 전체 Work 감소 | D Idle 사용 | 판정 |
|---|---|---:|---:|---:|---:|---|---|---|---|
| KAIROS, 공식 | vLLM 0.18.1 | — | — | — | — | — | — | — | `BLOCKED`: 공식 코드 미확보 |
| KAIROS-style Proxy | Native vLLM | 13,953.74 | 11.04 | 21.24 | 0.806 | Whole 대조 8/8 | 없음 | 7/64 이전 | 상대 Decode 실패 |
| FluidPD, 공식 | SGLang 0.5.4 | — | — | — | — | — | — | — | `BLOCKED`: 공식 코드 미확보 |
| Fenced FluidToken-style Proxy | Native vLLM | 17,385.10 | 5.670 | 8.06 | 0.469 | Suffix 대조 8/8 | 없음 | 1/64 이전 | 온라인 우위 미입증 |
| KAIROS + 동일 FFN, 공식 | — | — | — | — | — | — | — | — | `BLOCKED`: 공식 코드 미확보 |
| FluidPD + 동일 FFN, 공식 | — | — | — | — | — | — | — | — | `BLOCKED`: 공식 코드 미확보 |

Proxy 표는 4.6572 req/s, 독립 시작 1회다. 바로 위 4.009 req/s 표와 직접 비교하지 않는다. 같은 FFN을 적용한 두 Proxy는 별도의 무계측 4.009 req/s 설정에서 확인했다. KAIROS-style + Late9는 0/128건을 이전했다. TTFT p95는 27,024.15ms, TBT p99는 8.198ms, TPOT p95는 5.758ms였다. FluidToken-style + Late9는 1/128건을 이전했다. TTFT p95는 27,205.02ms, TBT p99는 8.093ms, TPOT p95는 6.472ms였다. Joint req/s는 둘 다 약 0.283이었다. 두 정책을 강제로 적용한 별도 정합성 대조에서는 각각 같은 Late9 P-only와 8/8건이 일치했다. 공식 구현이 제공하는 모든 제어를 대신하지 않는다.

## 4. 재현 및 증거 수준

[재현 절차와 환경](../pd_native_salience_ffn_idle_parallelism/README.md) · [실험 계획](pd_native_salience_ffn_idle_parallelism_poc_spec.md) · [원시 결과와 명령](../pd_native_salience_ffn_idle_parallelism/evidence/) · [PNG/PDF/CSV](../pd_native_salience_ffn_idle_parallelism/figures/)

[독립 시작별 통계와 짝지은 CI](../pd_native_salience_ffn_idle_parallelism/evidence/online_matrix_final.json) · [HTTP 지표 재계산](../pd_native_salience_ffn_idle_parallelism/evidence/http_receipt_recalculation.json) · [GPU 버닝 복원 확인](../pd_native_salience_ffn_idle_parallelism/evidence/resource_restoration_verified.json)

Native HTTP 기록 307개의 지표를 다시 계산했다. 총 제공 요청은 26,688건이었다. 이전 Inline Selector 진단의 실패 한 건을 남겼다. CPU 회귀 테스트 6건과 원본 wheel에 대한 두 Patch의 적용 검사를 통과했다.

- Qwen3-8B Revision은 `b968826d9c46dd6066d109eabc6255188de91218`이다. 30B-A3B는 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`다. 30B-A3B에서는 Native 부하와 Profiler만 확인했다. MoE와 TP의 FFN Patch 성능은 미측정이다.
- TTFT는 예정 Arrival부터 Client의 첫 Output까지다. TBT는 양의 Client 전달 간격을 사용한다. TPOT는 요청별 첫 Token과 마지막 Token 사이의 시간을 간격 수로 나눈 값이다. 추가 토큰이 없는 완료 요청은 Decode 지연 분모에 넣지 않고, 절대 Decode Gate에는 통과로 처리한다. 실패 요청은 SLO 분모에 남는다.
- Joint Goodput은 TTFT ≤5,000ms, 모든 양의 TBT ≤34ms, TPOT ≤33ms/token과 기존 완료 상한 60초를 통과한 요청 또는 출력 Token을 측정 기간으로 나눈다. 지연 Quantile은 완료 요청에서 계산한다. 제공 QPS, 완료 QPS와 유한 요청군의 Goodput을 구분했다.
- 표의 값은 Start별 통계의 평균이다. CI는 짝지은 독립 서버 시작 비율의 Bootstrap이다. 같은 Start의 요청을 독립 실행으로 취급하지 않았다. N3이므로 CI의 해상도는 낮다.
- GPU UUID, 실제 실행 명령, Native 파일 해시, 모델 Revision, 도착 Seed 및 Manifest SHA는 실행별 Receipt에 있다. 대형 Nsight Binary는 서버에 보존하고 Digest를 기록했다. 집계 및 재생성에 필요한 압축 CSV는 Git에 포함한다.
- 이 판정은 조사한 H100, Qwen3, vLLM Build, 정책 및 부하 범위에 한정한다. 별도의 공식 Baseline 포팅, 충분한 관측 검증을 거친 Decode 원인 계측, 새 Heldout에서의 적용을 후속 연구로 남긴다.
- Native 행 단위 FFN Offload, 가중치 폭 축소, 온라인 Look-ahead 적응 정책 및 SP의 동일 Runtime 강한 대조는 최종 성능에 포함되지 않았다. 앞서 확인한 독립 Span의 인과성 문제를 피하기 위해 실제 D 선행 계산은 연속 Prefix만 사용했다.
