# Native vLLM Late-FFN Runtime 검증

Native vLLM 0.32.0+cu129의 V2 Model Runner를 사용했다. Patch는 실제 계산 대상 행만 모은다. Native MLP가 해당 행에서만 실행된다. 생략한 행은 FFN 잔차 갱신을 받지 않는다. Attention, KV, RoPE와 Decode 행은 유지한다.

원본, 패치 OFF, 패치 ON을 구분했다. 첫 파일럿은 V1 Hook을 사용했다. V2 Worker가 그 Hook을 실행하지 않았기 때문에 그 수치는 FFN 축소의 증거에서 제외했다. 수정 후 V2 Worker의 요청별 Prompt Offset으로 실제 생략 행을 확인했다.

**그래프 정합성 주의:** 다음 표의 최초 FFN 패치는 작은 D Chunk에서 CUDA Graph 입력 주소 위반을 재현했다. Node의 이전 입력 주소를 재생하는 경로다. 이 버전의 ON 성능은 진단 자료로 남긴다. 별도 [버퍼 수명 수정 Patch](../pd_native_salience_ffn_idle_parallelism/native_vllm_0320_graph_lifetime.patch)는 Native Attention과 같이 호출자 소유 Output Buffer에 쓴다. 기존 실행 수치를 새 Patch의 수치로 사용하지 않는다.

주소 검사를 켠 상태에서, 원래 Patch의 D는 첫 재생 검증 중 입력 주소가 달라 종료됐다. 별도로, 여러 보조 요청이 같은 Step에 들어오는 진단을 실행했다. 최초 Fence는 하나의 보조 Step을 전제로 했으므로 검사에서 종료됐다. 수정본은 이미 보조 요청을 선택한 Step의 나머지 보조 요청을 보류한다.

버퍼 수명과 Scheduler 검사를 수정한 후, 같은 주소 검사에서 128→1,024 두 단계의 D 체크포인트를 실행했다. 모든 8건에 Native APC 재사용 128 Tokens와 D→P 재사용 1,024 Tokens가 있었다. 같은 FFN 정책의 P-only와 최종 Greedy Token 8/8건이 일치했다. [원래 주소 오류 기록](../pd_native_salience_ffn_idle_parallelism/evidence/graph_original_debug/server/lane1_d.log)과 [수정 후 대조](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_guarded_debug)를 보존한다.

## 고정 입력·출력, 독립 시작 3회

Qwen3-8B, H100 GPU 0–1, 16,384/16, Dense Model, KV 24GiB/GPU, 블록 128이다. Full과 Late9 모두 Native 상태를 사용했다. ON은 합성 입력에 균일한 보호 행을 사용했다. 이 표는 품질 자료가 아니다.

| Offered req/s | 비교 | TTFT p95 비율 [95% CI] | TBT p99 비율 [95% CI] | TPOT p95 비율 [95% CI] | Joint Goodput 비율 [95% CI] |
|---:|---|---|---|---|---|
| 4.009 | OFF / 원본 | 1.001 [0.997, 1.004] | 1.031 [1.006, 1.053] | 0.999 [0.996, 1.002] | 1.000 [0.998, 1.001] |
| 4.009 | ON / 원본 | 0.888 [0.886, 0.890] | 1.005 [0.944, 1.065] | 1.012 [0.987, 1.042] | 1.202 [1.201, 1.203] |
| 8.019 | ON / 원본 | 0.923 [0.923, 0.924] | 1.011 [0.950, 1.078] | 0.984 [0.965, 0.998] | 1.158 [1.158, 1.158] |

낮은 두 과부하점의 Decode 통과는 원본 384/384, ON 384/384와 381/384였다. 원본과 OFF의 TTFT는 비슷했다. 상대 TBT의 CI 상한은 각각 1.05를 넘었다. 따라서 FFN 단일 축의 최종 성능 및 Decode 보호를 함께 통과했다고 선언하지 않는다.

같은 Server Start에서 발생한 Token은 독립 반복으로 간주하지 않는다. 표는 짝지은 독립 시작 비율 3개의 평균이다. 가능한 짝지은 Bootstrap 재표집으로 CI를 계산했다. N3의 CI는 해상도가 낮다.

## 구조적 계산량과 전달 비용

자연 출력 Held192에서 총 Prompt 행은 1,945,925개였다. 실제로 생략한 FFN 행×Layer는 8,673,786개였다. 측정한 행에 Qwen3의 구조를 대입하면 P의 Prefill FLOP이 7.50% 감소했다. 이 수치는 GPU Kernel 시간의 감소율이 아니다. Gather, Scatter, FFN 밖의 Norm과 Launch 비용은 따로 남는다.

초기 자연 출력의 Inline BM25에서 TBT 위반은 11건이었다. 이 중 10건은 해당 D Worker의 기록된 Host Step Gap 최댓값이 34ms 미만이었다. 이 관측만으로 모든 전달 지연을 CPU에 배정하지 않는다.

BM25의 계산 장소를 Inline에서 별도 스레드로 바꾸는 대조를 실행했다. 요청의 발행 순서를 유지했다. 첫 독립 시작에서 Decode 통과는 Inline 183/192, Thread 191/192, Full 191/192였다. TBT p99는 각각 29.65, 15.58, 14.63ms였다. 결과는 전달 경로가 원인의 일부임을 지지한다. D Kernel의 비용을 직접 분해한 값은 아니다.

독립 3회에서 절대 Decode 통과는 Full 570/576, Inline 546/576, Thread 573/576이었다. 그러나 Thread/Full TBT p99 비율은 1.112 [1.074, 1.151]이었다. 스레드 분리로 상대 보호 기준까지 회복하지는 못했다.

중부하 3.6421 req/s에서 Natural Full의 출력 길이를 요청별로 고정한 대조도 실행했다. 세 Arm 모두 1,769 Output Token을 전달했다. 원래 출력의 내용이나 품질을 재현하는 대조는 아니다. TBT p99는 Full 14.71ms, FFN만 적용 15.79ms, 결합 15.79ms였다. 따라서 출력량 차이만으로 관측한 Tail 차이를 설명할 수 없다.

[독립 시작 원시 지표](../pd_native_salience_ffn_idle_parallelism/evidence/online_matrix.json) · [Held192 FFN 행](../pd_native_salience_ffn_idle_parallelism/evidence/ffn_v2_gate/work_bm25_held192.json) · [Native Patch](../pd_native_salience_ffn_idle_parallelism/native_vllm_0320.patch)

## 수정 Patch의 동일 출력량 대조

GPU 0–1, 같은 Held192와 3.642 req/s 도착 Trace다. 첫 Native 자연 출력의 요청별 길이를 고정했다. 모든 Arm에서 1,766개 토큰을 전달했다. 새 출력 생성 내용이 원본과 같다는 뜻은 아니다. 이 대조는 독립 시작 1회이고 품질 평가에 포함하지 않았다.

| Method | TTFT p95 (ms) | TPOT p95 (ms/token) | TBT p99 (ms) | Decode 통과 |
|---|---:|---:|---:|---:|
| 공통 OFF | 7,083.88 | 6.773 | 13.487 | 192/192 |
| BM25 Late9 | 5,026.78 | 6.857 | 16.051 | 191/192 |
| 같은 Late9 + D Prefix | 4,049.32 | 6.878 | 18.574 | 192/192 |

같은 Late9 정책 대비 결합의 TBT p99는 15.7% 높았다. 전체 출력량 및 요청별 길이를 맞춰도 차이가 남았다. 결합의 가장 긴 양의 전달 간격 14개 중 0개가 보조 RPC와 겹쳤다. 모두 첫 토큰 다음 간격보다 나중에 발생했다. 별도 512 Prefix 계측에서 D Worker의 Host Step Gap p99는 Full 12.01ms, 결합 17.69ms였다. 이는 Native Worker 경계의 비교다. D Kernel의 순수 서비스 시간이나 Client 전달 간격이 아니다.

[동일 출력량 원시 대조](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_equalwork) · [512 Prefix Worker 계측](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_prefix512/work_combined.json)

## 원본과 순수 Patch OFF

위의 공통 정책 대조와 별도로, 원본과 수정 Overlay만 적용한 OFF를 비교했다. 두 Arm 모두 P cap, 양방향 Prefix, D Fence 및 FFN 생략을 켜지 않았다. Held192, 3.642 req/s다. 첫 짝은 GPU 0–1, 나머지 두 짝은 GPU 6–7이다. 각 짝에서 GPU가 같다. 실행 순서를 바꿨다.

| 지표 | 원본 Start-mean | 순수 Patch OFF Start-mean | 짝지은 OFF/원본 [95% CI] |
|---|---:|---:|---|
| TTFT p95 (ms) | 6,374.85 | 6,352.85 | 0.997 [0.992, 1.001] |
| TPOT p95 (ms/token) | 6.759 | 6.866 | 1.016 [1.005, 1.026] |
| TBT p99 (ms) | 14.732 | 14.787 | 1.018 [0.899, 1.130] |
| Joint Goodput (req/s) | 2.344 | 2.344 | 1.000 [0.999, 1.002] |

이 설정에서 Patch OFF의 TTFT 또는 Joint Goodput 손실은 확인하지 못했다. TBT p99의 점추정은 비슷했으나 5% 상대 비열등성은 입증하지 못했다. 절대 Decode는 원본 574/576, 순수 OFF 575/576건이 통과했다. 양방향 준비와 P cap이 있는 공통 OFF는 이 대조에 합치지 않았다.

## 실제 배치와 CUDA Stream 범위

Held192 512 Prefix 진단에서 P의 실제 Scheduled Token Row p50/p95는 Full과 결합 모두 8,192/8,192였다. P Step의 요청 수 p95는 Full 3건, 결합 2건이었다. Prompt를 실행한 P Step은 251 → 276회였다. CUDA Stream 범위 p50은 229.35 → 206.70ms였다. 배치 구성과 Step 수가 달랐다. 단일 Step 감소율을 전체 GPU Kernel Time 감소율로 계산하지 않는다.

D의 보조 Prompt Step은 507회였다. 모든 해당 Step은 한 요청이고, 실제 Scheduled Token Row는 128이었다. Stream 범위 p50/p95/max는 11.73/25.08/41.91ms였다. 독립 보정에서 34ms 이내였던 범위는 실제 Natural 조건에 대한 보증이 아니었다. 계측한 범위에는 기다림이 포함된다. 이 범위를 Kernel 실행시간이나 Client TBT로 표현하지 않는다.

[Full 실제 배치](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_prefix512/geometry_cuda_full.json) · [결합 실제 배치](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192_prefix512/geometry_cuda_combined.json)
