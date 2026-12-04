# Native vLLM의 연속 D 선행 Prefill과 Resume

**연속 요청 수준의 D→P KV 재사용과 Resume을 실제 Native vLLM에서 확인했다.** D는 이미 도착하여 FIFO에 대기 중인 요청만 준비한다. P는 준비 완료를 기다리지 않는다. 준비된 KV가 없으면 Native Prefill을 실행한다.

## 구현 경계

1. D가 128-token 정렬 Prefix의 KV를 먼저 만든다. 이 결과는 Native NIXL로 게시한다.
2. D는 같은 요청의 Native APC 블록을 재사용하여 두 번째 체크포인트까지 이어서 실행한다. 요청 간 반복 Prefix 캐시는 사용하지 않는다.
3. P는 준비된 유효 체크포인트만 가져온다. 원래 Position에서 Suffix를 계속 계산한다. 모든 Attention 의존성을 유지한다.
4. Native D 스케줄러는 Foreground가 있으면 새로운 선행 단계를 실행하지 않는다. 비동기 버전은 직전 보조 단계의 Worker 완료를 받은 후에만 그다음 단계를 보낸다.
5. P가 먼저 시작하면 D 작업을 취소한다. 이미 게시한 KV는 Native ACK와 Lease로 관리한다. 사용하지 않은 GPU 작업을 이득으로 계산하지 않는다.

원본 모델을 쓰는 P/D 정합성 대조를 먼저 수행했다. D→P 512-token Prefix는 초기 Fixed16과 자연 출력에서 각각 8/8건이 동일했다. 자연 출력은 두 장치에 동일한 FFN 규칙을 적용한 대조도 포함한다. P→D Suffix는 별도 경로다. 작은 청크 조합의 실패를 [비교군 보고서](pd_kairos_fluidpd_reproduction_summary.md)에 남겼다.

## 체크포인트 크기

Qwen3-8B, BF16, 16,384/16, Offered 4.6572 req/s, 64건, GPU 6–7이다. 공통 정책은 P in-flight cap 4와 D 동기 스케줄링이다. 이 표는 독립 시작 1회의 진단 계측이다.

| 설정 | 유효 Prefix 요청 | 실제 재사용 Token | 두 번째 Resume 완료 | TTFT p95 (ms) | TPOT p95 (ms) | TBT p99 (ms) | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공통 Native | 0/64 | 0 | 0 | 17,585.70 | 9.38 | 12.17 | 64/64 |
| 128→512 | 59/64 | 30,208 | 59 | 17,296.43 | 9.56 | 12.02 | 64/64 |
| 128→1,024 | 59/64 | 60,416 | 59 | 16,670.93 | 9.22 | 12.09 | 64/64 |
| 128→4,096 | 59/64 | 7,552 | 0 | 17,594.57 | 9.02 | 11.40 | 64/64 |

4,096 목표에서는 두 번째 RPC 59건을 모두 P 시작 시점에 취소했다. 512 목표에서는 D가 계산한 Prefix 행 30,208개를 P가 모두 재사용했다. 모델 구조로 계산하면 P의 Prefill FLOP이 2.16% D로 이동했다. Full-model 연산량은 줄지 않았다. KV 전송, CPU 시간 및 Graph 간격은 이 FLOP에 포함되지 않는다.

## Decode 우선 실행

처음에는 128-token 보조 GPU Step도 관측 범위 최댓값과 활성 Decode 보호 예산을 합치면 제한에 걸렸다. 보조 실행을 허용하지 않은 초기 실험은 실제 재사용 0건이다.

다음 정책은 Front-end가 D에 실행 중인 요청이 없을 때만 보조 작업을 요청한다. Native 스케줄러가 실제 Foreground 상태를 다시 검사한다. 보조 작업 하나가 D 첫 Admission을 지연시킬 수 있다. 이미 실행할 수 있는 Decode를 뒤로 보내지 않는다. 단일 측정 최댓값을 미래에 대한 보증으로 쓰지 않는다.

동기 스케줄링은 강한 원본 Native Decode보다 느렸다. 따라서 비동기 Decode를 보존하고 보조 작업에만 Worker 완료 Fence를 추가했다. GPU 4–5의 64건 파일럿에서 Native와 1,024 Prefix의 TTFT p95는 17,566.03과 16,643.65ms였다. TBT p99는 7.91과 7.97ms였다. Decode SLO는 모두 64/64였다. 이 비교의 CUDA Step 계측은 진단이다.

Host no-inflight 구간과 D의 물리 Idle은 다르다. 보조 HTTP 구간에는 Admission과 Pause가 포함된다. 해당 시간 전체를 GPU 실행 시간에 넣지 않았다.

128건 비동기 반복의 첫 시작에서 Stock의 P→D READ는 309,237,645,312 bytes였다. 결합 Arm은 P→D 290,929,508,352 bytes, D→P 18,308,136,960 bytes였다. Native NIXL의 Receiver 카운터다. 같은 요청의 D-local KV를 활용하여 방향별 분포는 바뀌었으나 총 READ bytes는 같았다. D no-inflight Host 구간 35.394초 중 보조 RPC와 겹친 구간은 15.602초였다. 이는 GPU Busy가 아니다.

결합 Arm의 새 Held192에서는 F1 +0.78%p [−2.64, +4.27]였다. 비열등성은 통과하지 못했다. 이후 원래 FFN Patch의 D 체크포인트에서 Native CUDA Graph 주소 오류를 재현했다. 정확한 D→P 경로 자체의 성공과, 버퍼 수명을 위반한 FFN 결합 경로의 결과를 분리한다.

수정 Patch의 주소 검사 대조에서는 같은 FFN 정책의 출력 8/8건이 일치했다. 별도의 Natural64 진단에서 54/64건이 Prefix를 재사용했다. 49건은 두 번째 계산을 완료했다. 재사용량은 50,816 Tokens였다. P-only 대비 출력 Token은 62/64건이 일치했다. 짝지은 F1은 −0.29%p [−0.90, +0.02]였지만, 이 진단의 상대 TBT는 보호 기준을 통과하지 못했다. 따라서 작은 정합성 대조와 자연 부하의 성능 판정을 구분한다.

## 수정 Patch로 실행한 Work 회계

GPU 2–3, Held192, 3.642 req/s에서 체크포인트 한도를 512 Tokens로 낮추고 Native Worker 행을 기록했다. 이 실행은 계측 진단이다. 별도의 무계측 실행으로 성능을 확인한다.

| 측정 또는 구조적 계산 | Full | BM25 Late9 + D Prefix |
|---|---:|---:|
| P Prompt 행 | 1,945,925 | 1,882,821 |
| P에서 생략한 FFN 행×Layer | 0 | 8,447,814 |
| D에서 생략한 FFN 행×Layer | 0 | 234,036 |
| D 보조 Prefill 실행 행 | 0 | 64,896 |
| P가 검증하여 재사용한 D 행 | 0 | 63,104 |
| P에서 사용하지 않은 D 실행 행 | 0 | 1,792 |
| P 구조적 Prefill FLOP | 34,904,550,424,117,248 | 31,467,310,087,864,320 |
| D 보조 구조적 Prefill FLOP | 0 | 840,574,168,989,696 |

동일한 D 필수 첫 연산은 두 Arm에서 제외했다. P의 구조적 FLOP은 9.85% 감소했다. 사용하지 않은 D 계산까지 포함한 P+D 구조적 FLOP은 7.44% 감소했다. 이 값은 원본 모델 구조와 실제 수행 행으로 계산했다. 하드웨어 Counter, GPU 시간 또는 Online 개선율은 아니다.

깨끗한 Fixed16 첫 시작의 재검증에서 Stock과 결합의 총 Native NIXL READ Counter는 모두 288 GiB였다. 결합은 이 중 17.05 GiB를 D→P에서 읽었다. P→D는 270.95 GiB였다. 결합의 Host no-inflight 35.321초 중 D 보조 RPC와 겹친 부분은 15.665초였다. Decode의 물리 GPU Idle을 모두 활용했다는 뜻이 아니다.

[512 계측의 Full 행](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_prefix512/work_full.json) · [512 계측의 결합 행](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_prefix512/work_combined.json) · [수정 Patch의 NIXL Counter](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_methods_s1/delivery_analysis.json)

## P Admission 대조

GPU 4–5의 Held192에서 P in-flight cap만 4에서 2로 변경했다. 모델, 실제 입력, 도착 시각, Late9 정책, D Quantum 128 및 최대 Prefix 1,024는 유지했다. 서버 시작 한 번의 대조다.

| P cap | 실행 | TTFT p95 (ms) | TBT p99 (ms) | Joint req/s | Prefix를 사용한 요청 |
|---:|---|---:|---:|---:|---:|
| 4 | P-only | 4,881.91 | 13.671 | 3.263 | 0/192 |
| 4 | 결합 | 3,982.31 | 16.176 | 3.519 | 126/192 |
| 2 | P-only | 5,751.65 | 18.582 | 2.675 | 0/192 |
| 2 | 결합 | 4,379.21 | 17.384 | 3.453 | 148/192 |

cap 2는 D Prefix의 재사용을 늘렸으나 결합의 TTFT와 TBT를 cap 4보다 악화시켰다. cap 2에서 결합과 P-only만 비교하면 상대 TBT가 좋아 보인다. 같은 cap의 P-only가 먼저 악화된 결과다. 강한 cap 4 기준을 대신하지 않는다.

[P cap 대조 원시 결과](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_cap_admission_held192)

## 256건에서 확인한 지속 실행 한계

GPU 2–3, 16,384/16, 동일 Cold Prompt 256건, Offered 3.877 req/s다. 두 설정 모두 실제 D Native Quantum 128을 유지했다. 서버 시작은 각 설정 1회다.

| 게시 정책 | 재사용 요청 | 재사용 Prompt Tokens | 후반 128건 토큰 | TTFT p95 (ms) | TBT p99 (ms) | Joint req/s | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 및 최종 1,024 | 250/256 | 140,416 | 16,384 | 49,071.10 | 8.212 | 0.170 | 255/256 |
| 최종 1,024만 게시 | 250/256 | 256,000 | 131,072 | 46,854.84 | 8.127 | 0.174 | 255/256 |

128 Token을 먼저 게시한 실행은 121회의 요청 내 APC Resume을 확인했다. 이전 Descriptor를 최종 Descriptor로 대체하면 Front-end가 보수적으로 Pin 예산을 유지한다. 실험 후 보수적으로 남은 장부는 15,488 Tokens였다. 최종 1,024 Tokens를 더하면 한도 16,384 Tokens를 넘는다. 후반 128건에서 요청당 128 Tokens만 재사용했다. 이는 Front-end 장부의 한계다. HBM 누수 또는 Native NIXL 해제 실패를 입증한 결과가 아니다.

최종 체크포인트만 게시한 설정은 같은 네이티브 청크로 하나의 보조 RPC를 실행한다. 중간 Descriptor를 게시하지 않는다. 따라서 조기에 P가 도착하면 중간 KV를 사용할 수 없다. 이번 실행의 장부에는 대체된 체크포인트가 0 Tokens였다. 후반 128건 모두에서 1,024 Tokens를 다시 사용했다. 같은 요청의 두 RPC 사이 APC Resume을 확인한 실험과 구분한다. N256을 넘어 무한히 지속할 수 있다고 주장하지 않는다.

[256건 원시 A/B](../pd_native_salience_ffn_idle_parallelism/evidence/) · [요청 순서별 실제 재사용](../pd_native_salience_ffn_idle_parallelism/figures/finite_256_prefix_reuse.png)

## 게시 정책의 자연 출력 대조

GPU 6–7, Held192, 3.642 req/s에서 체크포인트 게시 정책을 바꿨다. 모든 Arm의 Late9와 P cap 4를 유지했다. D Quantum은 128이었다. 한 서버 시작에서 비교한 결과다.

| Method | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | 보조 RPC | 재사용 Token | Decode 통과 |
|---|---:|---:|---:|---:|---:|---:|
| P-only Late9 | 4,810.67 | 6.849 | 13.994 | 0 | 0 | 191/192 |
| 128 및 최종 1,024 게시 | 3,966.48 | 7.405 | 22.905 | 246 | 116,096 | 191/192 |
| 최종 1,024만 게시 | 3,944.60 | 7.004 | 14.829 | 125 | 116,736 | 191/192 |

최종 게시만 한 Arm은 TBT p99를 중간 게시 Arm보다 35.3% 낮췄다. 같은 P-only보다 6.0% 높았다. P-only 대비 F1 변화는 −0.22 [−0.88, +0.29]%p였다. 앞서 정한 품질 기준은 통과했다. 이 비교에서 재사용 Token 수는 거의 같다. 보조 RPC 수, 게시 횟수 및 실행 Cadence가 바뀌었다. 어느 한 내부 비용이 TBT 전체를 결정했다고 해석하지 않는다.

[게시 정책 자연 출력 대조](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_publish_natural192)

세 GPU Pair에서 최종 게시 정책을 독립 재검증했다. 각 짝에서 GPU, Arrival 및 Late9 정책을 일치시켰다. 최종 게시 / P-only의 TTFT p95 비율은 0.805 [0.798, 0.812]였다. Joint req/s 비율은 1.079 [1.065, 1.093]이었다. TBT p99 비율은 1.082 [1.016, 1.151]이었다. 상대 기준을 통과하지 못했다. 배치에 걸친 재사용과 품질 통과는 확인했지만, 최종 게시가 Decode 기준을 회복했다고 주장하지 않는다.

[체크포인트 원시 데이터](../pd_native_salience_ffn_idle_parallelism/evidence/bidi_quantum128) · [실행 행과 FLOP](../pd_native_salience_ffn_idle_parallelism/evidence/bidi_quantum128/work_ahead_q46.json) · [비동기 Fence 파일럿](../pd_native_salience_ffn_idle_parallelism/evidence/async_fence_pilot) · [Resume Figure](../pd_native_salience_ffn_idle_parallelism/figures/continuous_resume_timeline.png)
