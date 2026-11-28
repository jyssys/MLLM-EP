# MoE PD의 Decode 보호형 D 유휴 구간 활용

**판정은 `SCOPED_GO`다.** Qwen3-30B-A3B의 16K 입력·Fixed16으로, D가 비면 미실행 P FIFO 앞쪽 요청을 옮기고 Native D 제출을 한 번에 하나로 제한했다. 독립 D 수신기를 양쪽에 적용한 동일 자원 대조에서 N128의 두 부하와 N512의 한 부하 모두 앞/뒤 Native 대비 TTFT p95가 15% 이상 낮았고 TPOT p95와 TBT p99 변화가 각각 +5% 이내였다. 이 보호 범위는 Qwen3 한 모델과 명시한 workload·CPU 부하 생성 구조다. 공유 client 및 Natural EOS의 측정 범위는 별도로 적었다.

## 실험 계약

동일 H200 GPU5/6에서 Qwen3-30B-A3B `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, BF16 원본, Native vLLM NIXL·FA3·CUDA Graph, APC Off 및 P/D 48 GiB KV로 비교했다. P의 토큰 예산은 B16384다. D의 후보 및 기준선 토큰 예산은 각 실행에서 일치시켰다. 고정 16K 입력은 기존 길이 제어 LongBench, Natural EOS는 원본 길이 문서다. 요청당 TTFT는 예정 도착부터 셌고, D가 보류한 Native KV의 대기 시간을 전부 포함했다.

절대 Decode는 TPOT ≤33 ms 및 관측한 ITL 전부 ≤34 ms다. 주 승격 조건은 TTFT p95 15% 이상 감소, TPOT p95와 client ITL p99 모두 Native 대비 5% 이내 증가, 절대 Decode ≥95% 및 Native 대비 비열등이다. Native와 동일한 trace·GPU·budget에서 판정했다. Client SSE의 동시 수신 token은 시각을 공유한다. 별도 엔진 시간이 추가로 관측되는 경우 계측 종류와 영향을 표시한다. [사전 기준 및 선행연구](moe_pd_decode_protected_idle_prior_work.md)

## 첫 두 물리 온라인 실험

D가 완전히 비어 있을 때만 D-local 요청 하나를 선택했다. 해당 요청의 전체 stream이 끝날 때까지 새 Native D 요청은 gateway에서 기다렸다. 이전 B5에서 발생한 Native와 D-local 요청의 동시 실행을 없앴다. P의 요청 도착 정책은 동일했다. 이 상태로 대기한 Native handoff를 동시에 풀면 TBT가 악화됐다. Native D 제출을 한 번에 하나로 제한하면 대부분의 악화가 줄었다. 이어서 P의 두 번째 이상 미실행 요청을 gateway FIFO에 유지하고, P 진행에 필요한 credit을 먼저 할당한 뒤 D가 비면 맨 앞 미실행 요청을 넘겼다. 한 번 발행한 P prompt의 연산을 이동하거나 중복 실행하지 않는다.

| 동일 16K/Fixed16 N64 | Native TTFT p95 → 후보 | Native TPOT p95 → 후보 | Native ITL p99 → 후보 | 절대 Decode | D 보조 요청 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B8192 D 전체 stream 격리, 3.215 | 7.172 → 4.435 s | 2.729 → 4.812 ms | 7.270 → 13.898 ms | 64 → 63/64 | 7 |
| B8192 D 전체 stream 격리와 cap1, 3.215 | 7.172 → 4.644 s | 2.729 → 3.213 ms | 7.270 → 7.136 ms | 64 → 64/64 | 7 |
| B16384 D FIFO와 cap1, 3.215 | 7.164 → 2.736 s | 3.637 → 2.881 ms | 5.823 → 7.424 ms | 64 → 64/64 | 18 |
| B16384 D FIFO와 cap1, 2.314 | 2.573 → 1.929 s | 3.545 → 3.625 ms | 7.363 → 9.056 ms | 64 → 64/64 | 12 |

```mermaid
flowchart LR
    arrival[예정 도착] --> waiting[미실행 요청 FIFO]
    waiting -->|P credit 우선| prefill[Native P Prefill]
    prefill -->|완료 KV| ready[Native D 제출 대기]
    waiting -->|P backlog 및 D 완전 유휴| assist[D-local Prefill 및 Decode]
    assist -->|전체 stream 완료| submit[Native D 제출 허용]
    ready -->|도착 순서, 동시 1개| submit
    submit --> decode[Native NIXL 및 Decode]
```

고부하 B16384 FIFO의 64건 중 18건이 D에서 전부 실행됐다. D-local 및 Native HTTP stream의 교집합은 0이었으며 Native handoff 보류 p95는 379.7 ms였다. P credit 1 조건에서 보조를 끈 대조의 TTFT는 9.267초였다. 외부 credit으로 P에 부가 비용이 생길 수 있어 보조의 결과를 실제 Native 7.164초에도 비교했다. 같은 D HTTP 격리 조건에서 Native 동시 제출 2개를 허용하자 ITL p99가 19.167ms로 증가했다. 이후 검증은 이 원인 대조를 기반으로 cap1을 우선했다.

B8192 고부하 Native 반복 두 번의 client TPOT p95는 2.729/3.535 ms, ITL p99는 7.270/6.061 ms였다. 같은 출력이 64/64 일치했고, 기본 Prometheus의 EngineCore 평균 TPOT는 4.265/4.250 ms였다. Cap1 후보의 engine 평균은 4.279 ms이며 대기 일괄 해제를 허용한 후보는 4.779 ms였다. B16384의 Native/FIFO cap1 평균도 4.294/4.289 ms에 가까웠다. 이는 동일한 평균과 변동하는 client tail을 함께 보여준다. 평균으로 상대 tail 통과를 판정하지 않았다. [B8192 원자료 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/gate_pilot.json) · [B16384 원자료 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/fifo_screen.json)

## D scheduler가 추가 Prefill만 보류하는 경우

D의 Native `AsyncScheduler`를 유지하고 Native가 대기 또는 실행 중이면 표시된 D-local prompt chunk만 다음 step에서 건너뛰게 했다. B4096에서 방법을 끈 같은 scheduler로 비교했다. 3.215 req/s의 TTFT p95는 **7.186→4.521초**, ITL p99는 **7.392→16.113 ms**, 절대 Decode는 64/64→62/64였다. 2.314 req/s에서도 별도 두 tail 지표 및 절대 Decode 기준을 통과하지 못했다.

두 후보 실행에서 34 ms를 넘은 토큰 간격은 모두 다른 Native 요청이 D에 제출된 후 그 첫 토큰을 내기 전 구간과 겹쳤다. 특히 고부하에서 실패한 두 D-local 요청의 142.5/144.6 ms 간격은 다른 Native 요청의 이 구간에 모두 포함됐다. 실제 GPU 복사 및 READY 시각은 이 실험에서 계측하지 않았다. 따라서 이 결과는 Native handoff와 동시 실행이 추가 Prefill을 제외한 뒤에도 남는 병목 후보임을 보여준다. [Fence 원자료 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/fence_screen.json) · [스케줄러 구현](../moe_pd_prefill_heavy_idle_compute_discovery/decode_priority_scheduler.py)

## 첫 N128 재시작과 엔진 시각

P, D, client를 각각 NUMA 1의 서로 다른 물리 CPU 코어에 고정했다. 독립 Poisson seed `20261130`에서 Native/FIFO/Native 순서로 실행했다. 3.215 req/s에서 Native TTFT p95는 **10.366·10.659초**, FIFO는 **3.535초**였다. FIFO에서 34/128건과 557,056 prompt token을 D가 실제로 처리했다. Native P/D SM 활동 **93.76%/7.97%**는 FIFO에서 **75.58%/35.94%**였다. NIXL은 **206.16→151.40 GB**였고 양쪽 절대 Decode는 **128/128**이었다. Client ITL p99는 **6.661·7.463→9.003 ms**로 상대 기준에 미달했다. 2.314 req/s에서도 Native **2.547·2.710→1.720초**로 TTFT가 낮아졌으며 client ITL p99 **6.629·6.077→8.403 ms**였다. [동일 호스트와 두 Native arm](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_clean_s20261130.json)

동일 seed로 서버를 재시작해 vLLM 정식 `stat_logger_plugins`에서 실제 `EngineCore` 시간을 별도로 수집했다. 고정 출력을 완료한 모든 128건과 1,920개 token 간격을 각 arm에서 정확히 연결했다. 아래 TPOT/TBT는 엔진 시각이다.

| 요청률 | Native TPOT p95 앞/뒤 | FIFO TPOT p95 | Native TBT p99 앞/뒤 | FIFO TBT p99 | 증거 |
| --- | ---: | ---: | ---: | ---: | --- |
| 3.215 | 4.335 / 4.305 ms | 4.459 ms | 5.053 / 4.882 ms | 4.879 ms | `DIAGNOSTIC` |
| 2.314 | 4.279 / 4.292 ms | 4.468 ms | 4.900 / 5.231 ms | 4.851 ms | `DIAGNOSTIC` |

각 부하의 FIFO는 엔진 시간의 두 상대 지표에서 두 Native 대조 대비 5% 이내였다. Client 수신 ITL p99는 관측 실행에서도 두 Native보다 높았다. 동등 비계측 실행과 비교한 최대 변화가 여러 arm에서 5%를 넘었고, 관측이 인과적으로 차이를 유발했는지는 분리하지 못했다. 엔진 계측을 `DIAGNOSTIC`으로 유지했다. [엔진 원시 집계 및 5% 비교](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_engine_exact_s20261130.json)

## 주기 계측을 뺀 클라이언트 재현

새 Poisson seed로 서버를 재시작하고 같은 CPU 고정 조건에서 트래픽 중 주기 NVML 및 `/metrics` 요청을 제외했다. 전후 누적 Prometheus 카운터와 실제 client SSE는 계속 기록했다. 원래 SLO 및 percentile 계산을 적용했다. `20261201`, 3.215 req/s, N128의 FIFO→Native→FIFO 순으로는 두 FIFO 실행 모두 Strict Decode와 TTFT 기준을 충족했다. Native **13.187초 / 3.239 ms / 4.905 ms**에 대해 두 FIFO의 TTFT p95는 **6.048초 / 6.432초**, TPOT p95는 **3.383 / 3.304 ms**, ITL p99는 **5.052 / 4.864 ms**였다. 절대 Decode SLO는 모든 arm에서 128/128이었다. 이 재현 범위에서 TTFT p95 **51.2–54.1%**와 Joint Goodput **80.9–86.4%** 개선을 관측했다.

`20261201`의 공칭 2.314 req/s는 실제 코호트 평균 2.360 req/s였다. 같은 Native를 사이에 둔 두 FIFO 실행은 TTFT p95를 **47.3% / 53.9%** 줄였다. 한 실행은 p99 ITL **+7.50%**였고 다른 실행은 **+1.87%**로 두 tail 기준을 충족했다. 별도 `20261202`의 공칭 2.314 req/s는 Poisson 표본에서 실제로 **2.759 req/s**가 들어와 독립 P 완료율을 초과했다. 이 seed의 FIFO는 TTFT p95 **약 68%**를 줄였고 가까운 두 Native 중 하나에 대해 양 tail 기준을 충족했다. 같은 seed의 공칭 3.215 req/s는 실제 3.833 req/s였고 두 Native 대비 ITL p99가 **8.9–9.1%** 늘었다. 이들 조건의 모든 Fixed16 실행은 절대 Decode 128/128이다. [seed 20261201](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_lean_s20261201.json) · [seed 20261202 및 실제 도착률](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_lean_s20261202.json)

## 원본 문서와 Natural EOS

길이를 늘리지 않은 LongBench 장문 64건에서 EOS를 허용하고 생성 상한은 128 token으로 고정했다. 관측 출력 중앙값은 7 token이다. 1.8 req/s에서 두 Native TTFT p95는 **1.853 / 1.206초**, FIFO는 **1.473초**였다. 2.283 req/s에서는 **1.454 / 1.450→1.446초**였다. 두 부하 모두 FIFO의 Decode SLO는 **64/64**였고 Native는 각각 **54–56/64**, **55/64**였다. Client ITL p99는 두 부하 모두 **20.8–26.2 ms에서 4.8–5.0 ms**로 낮아졌다. 같은 P/D cap에서 보조를 끈 대조도 비슷한 Decode tail을 얻었다. 원본 장문에서는 두 Native 반복 대비 TTFT 15% 개선을 함께 재현하지 못했다. [Natural EOS 지연과 지연된 Native handoff](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_natural_s20261201.json)

공식 LongBench QA F1과 GovReport ROUGE-L로 64건씩 계산한 평균의 후보−Native 차이는 두 부하에서 **+0.040 / +0.018점**이었다. 출력 길이는 각 비교에서 64/64건 일치했고 전체 greedy sequence는 **59/64 / 60/64**건이 일치했다. D-local이 실제로 처리한 요청은 **4 / 7**건이다. 이 소규모 평가와 128-token 상한에서 관측된 품질을 보고한다. [공식 채점 코드](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py) · [1.8 결과](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/natural_quality_1_8.json) · [2.283 결과](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/natural_quality_2_283.json)

## 512건 장기 코호트와 클라이언트 간섭

별도 seed에서 원래 128개 prompt roster를 각기 고유 ID로 네 번 사용했다. APC는 껐다. 공칭 2.314 req/s에서 실현 평균은 **2.394 req/s**였다. Native TTFT p95 **6.042 / 6.016초**는 FIFO에서 **2.060초**로 약 66% 줄었다. 보조는 **115/512**건, 절대 Decode SLO는 **512/512**였다. FIFO의 완주율 **2.387 req/s**는 전체 도착 2.394 req/s에 근접했다. Joint Goodput은 **2.115 / 2.102→2.387 req/s**였다. 관측 기간의 처리율이며 장시간 도착률 상한은 따로 확인해야 한다.

FIFO의 TPOT p95 **3.543 ms**, ITL p99 **5.261 ms**는 Native 앞 대조 대비 **+1.77%/+7.36%**, 뒤 대조 대비 **+8.17%/+4.93%**였다. 두 대조에서 동시에 상대 기준을 지키지는 못했다. Native 경로를 유지한 397개 요청은 기준선과 모두 같은 출력 sequence를 생성했다. 이 그룹의 ITL p99는 **4.872→5.034 ms**였다. 실제 D-local로 간 115개만 비교하면 **5.213→7.930 ms**, full sequence 일치는 **73/115**였다.

FIFO의 9번째 이후 client gap 중 **6 ms 초과**인 D-local 구간 27개 중 **24개**, Native handoff 구간 15개 중 **14개**에 다른 요청의 P 응답 처리 시각이 들어 있었다. 같은 위치의 평상시 3.2–5.0 ms 간격에서 교집합은 각각 **2/735**, **1/2,698**이었다. 이 arm에서는 Native와 D-local D HTTP 구간의 동시 실행이 0이었다. 관측한 P 응답 처리와 D 수신 지연의 관계는 인과 확인을 위해 별도의 클라이언트 프로세스 대조가 필요하다.

N512 실험의 네 코호트는 각각 512/512 완료했고 GPU lease가 종료된 상태를 확인했다. 실행 중 launcher 파일을 갱신해 외부 셸이 계측 종료 이후 오류를 반환했다. 원시 요청 로그, 완료 상태 및 SHA-256을 기준으로 이 측정을 검증했고 이후 실행 중인 launcher는 편집하지 않았다. [N512 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_n512_s20261203.json) · [원자료 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_n512.tar.gz.manifest.json)

같은 `20261130` seed의 latency-only 재실행에서 두 FIFO 실행이 각 127/128을 완료했다. 두 누락은 D 제출 전 P HTTP의 `Server disconnected`였고 재시도 없이 측정했다. 교집합에 속한 완료 요청만으로 성공을 판정하지 않았다. 이후 시험의 gateway와 분리형 D 클라이언트는 서버의 5초보다 짧은 4초의 연결 유지 시간을 공통 적용했다. [동일 seed 실패 포함 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/pinned_lean_s20261130.json)

## KV 전송 대조

Pinned vLLM의 PULL 경로는 worker의 Decode forward 전에 descriptor를 준비해 NIXL READ를 제출한다. 두 H200에서 KV를 실제 cross-layer HND backing tensor로 할당하도록 설정했다. P/D 양쪽의 shape `[32768,4,48,16,256]`과 stride `[786432,196608,4096,256,1]`을 worker RPC로 확인했다. B4096 Native priming의 동일 24건이 같은 **38.65 GB**를 옮기는 동안 평균 descriptor 수는 **38,932→811/transfer**, vLLM 카운터의 평균 post 시간은 **127.73→6.06 ms**, 전송 시간은 **150.97→10.49 ms**였다.

이 layout에서 D scheduler의 prefill fence만 쓴 고부하 요청은 전체 64/64 Decode SLO를 통과했다. ITL p99는 **6.646→18.716 ms**였고 Strict Decode에 실패했다. 같은 layout의 FIFO는 **6.845→2.085초**로 TTFT p95를 줄이고 TPOT p95 +3.66%, ITL p99 +37.61%를 보였다. 전송 준비의 큰 비용을 제거해도, 실행 중인 Decode에 새 전송을 발행하거나 P/D 스트림 관측을 같은 client 프로세스에서 처리하는 조건이 남았다. [실제 할당, descriptor와 비교 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/transport_packed_b4096.json)

| 추가 N64 전송·scheduler 대조 | 장치 및 실행 증거 | 3.215 req/s 주요 결과 |
| --- | --- | --- |
| Page64와 Native PULL | 16K priming 평균 9,748 descriptors/transfer, post 32.15 ms 및 전송 41.94 ms | Prefill fence는 TTFT p95 −59.8%, ITL p99 +201.3%. 같은 layout의 FIFO는 TTFT −70.2%, ITL p99 +41.2%. |
| Native NIXL PUSH | P writer 64회, 103.08 GB. D READ 0회, 전체 1,048,576 입력 token을 외부 KV로 수신 | Prefill fence는 보조 1/64건으로 TTFT p95 −4.5%·−6.1%였다. 같은 PUSH 대조 대비 두 tail 및 절대 Decode를 충족했다. |
| Native PULL 신규 수신 fence | 이미 보낸 READ의 완료와 Decode는 유지하고, 출력 중 신규 async 수신 제출만 다음 step으로 미룬다 | TTFT p95 −38.9%·−39.9%, ITL p99 +18.2%·+10.3%. 64/64 절대 Decode 통과. |

세 대조 각각의 방법과 같은 transport를 사용한 Native를 짝지었다. 개별 경로는 목표의 두 요소 중 하나를 개선했다. 이 표의 방법들은 TTFT와 두 Decode tail 기준을 함께 충족하지 못했다. [Page64](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/transport_page64_b4096.json) · [PUSH](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/transport_push_b4096.json) · [수신 fence](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/transport_receive_b4096.json) · [원자료 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_transport.tar.gz.manifest.json)

## 독립 토큰 수신으로 다시 측정한 Native 대비 FIFO

Gateway의 P 응답 처리와 D SSE 읽기를 실제 다른 프로세스·CPU에 두었다. Native와 FIFO 양쪽에 동일하게 적용했다. 전송에 필요한 Unix socket 전달 이후 D의 실제 HTTP 토큰 수신 시각을 기록하고, TTFT의 시작점은 최초 예정 도착 그대로 유지했다. FIFO는 독립 D reader가 전체 스트림 완료를 돌려줄 때 Native 재개를 허용한다. API 스트림을 읽는 부하 생성기 배치이며 새 serving kernel과 별개의 검증이다.

기존에 관측·공유 수신에서 상대 기준을 통과하지 못했던 seed `20261130`의 3.215 req/s에서 Native 앞/뒤 TTFT p95는 **10.303 / 10.306초**, FIFO는 **3.925초**였다. Native TPOT p95 **3.364 / 3.287 ms**는 FIFO에서 **3.129 ms**, Native TBT p99 **5.002 / 4.795 ms**는 FIFO에서 **4.928 ms**였다. 앞/뒤 대조 모두 **TTFT 약 61.9% 개선**, **TPOT −7.0% / −4.8%**, **TBT −1.5% / +2.8%**로 통과했다. 32/128건이 D에서 prompt 전체를 처리했고 세 arm 모두 절대 Decode **128/128**이다.

공칭 2.314 req/s에서도 Native **2.709 / 2.619→1.871초**, TPOT p95 **3.200 / 3.255→3.241 ms**, TBT p99 **4.807 / 5.018→4.713 ms**로 양쪽 Native를 기준으로 통과했다. 22/128건을 D에서 처리했고 절대 Decode는 세 arm 모두 128/128이다. 별도 reader로 넘긴 후 실제 D HTTP 제출까지 걸린 IPC의 p95는 Native **7.06–7.09 ms**, FIFO **9.34–10.40 ms**였고 이 시간이 TTFT에 들어 있다. 같은 seed에서 6 ms 초과 late gap에 P 완료 시각이 들어간 공유 reader FIFO는 두 부하 각각 6회였고 분리형에서는 두 부하 모두 0회였다. 별도 서버 시작과 연결 유지 시간 변경이 같이 있었으므로 이 차이 전체를 단일 요인에 귀속하지 않는다. [분리형 N128 원자료 집계와 IPC 시간](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/isolated_reader_s20261130.json)

동일한 N512 trace에서 분리형 D reader를 쓰면 TTFT p95는 **6.189 / 5.765→2.250초**, TPOT p95 **3.221 / 3.441→3.326 ms**, TBT p99 **4.764 / 4.798→4.857 ms**였다. 양쪽 Native 대비 TTFT **61.0–63.7%** 개선, 최악 TPOT **+3.23%**, 최악 TBT **+1.94%**로 두 비교를 통과했다. 세 arm 모두 절대 Decode **512/512**이며 FIFO는 **108/512**건과 1,769,472 prompt token을 D에서 처리했다. Native handoff와 D-local HTTP의 겹침은 0이었다. Joint Goodput은 **2.092 / 2.148→2.383 req/s**, NIXL은 **824.63→650.69 GB**였다. 6 ms 초과 late gap 중 P 완료가 들어간 횟수는 공유 reader에서 **38**, 독립 reader에서 **0**이었다. 두 Native에 대한 full sequence 일치는 각각 **477/512**이며, Native 경로를 유지한 404건은 전부 일치했다. [분리형 N512 비교 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/isolated_reader_n512_s20261203.json)

## 마지막 조합 검증

KV packing, 신규 수신 fence, 독립 reader를 함께 쓴 B4096 N128에서 모든 arm이 절대 Decode 128/128을 충족했다. 고부하 FIFO는 두 Native 대비 TTFT를 **78.4–78.9%** 줄이고 두 비교에서 ITL p99를 **+0.97–3.57%** 안에 유지했다. TPOT p95 변화는 **+1.01%/+35.78%**로 Native 반복에 따라 달랐다. 같은 조합의 수신 fence는 고부하에서 ITL p99 **+13.93–16.87%**였고 공칭 2.314 req/s에서는 두 Native 중 하나에 대해서만 5% tail 기준을 충족했다. 최종 판정의 검증 범위는 양쪽 Native에 모두 통과한 기본 PULL B16384의 FIFO와 독립 reader다. [조합 검증 집계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/packed_receive_reader_s20261130.json) · [조합 원자료 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_combined.tar.gz.manifest.json)

## 재현 자료

- [초기 후보 Pareto](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/screening_pareto.svg) · [재시작 대조와 5% 경계](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/confirmation_pareto.svg)
- [초기 원자료 및 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_screen.tar.gz.manifest.json) · [N128·Natural EOS 원자료 및 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_confirmations.tar.gz.manifest.json)
- [최종 분리형 Pareto](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/isolated_reader_pareto.svg) · [분리형 N128/N512 원자료 및 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/raw_protected_isolated_reader.tar.gz.manifest.json)
- [이전 환경과 모델 자산 계약](moe_pd_prefill_heavy_idle_compute_poc_spec.md) · [동일 자원의 재시작 launcher](../moe_pd_prefill_heavy_idle_compute_discovery/run_protected_confirmation.sh)
- [코드·고정 환경·workload 다이제스트](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/source_receipts.json) · [종료 후 GPU0–7 버너 확인](../moe_pd_prefill_heavy_idle_compute_discovery/results/decode_protected/burner_restore.json)

동일 서버에서 branch 루트를 작업 디렉터리로 사용한다. 전체 실측은 검증된 GPU5/6 lease를 이용한다. 새 출력을 담을 경로만 사용한다.

```bash
dir=poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery
pkg=poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery
old=../h200_moe_idle_runs/frozen
prior=../h200_resource_pd_runs
runtime=../mllm_epd_runtime_env
runs=../h200_moe_protected_replay
python -m "$pkg.reseed" --source "$old/16384x16-n128.json" --seed 20261130 \
  --out "$runs/16384x16-n128-s20261130.json"
bash "$dir/run_protected_confirmation.sh" "$runs/isolated-aba" "$prior" "$runtime" \
  "$old/16384x16-n24.json" "$runs/16384x16-n128-s20261130.json" 20010 \
  split fifo ABA 3.215:fixed 2.314:fixed
python -m "$pkg.protected_eval" --raw-root "$runs/isolated-aba/online" --confirmation \
  --output "$runs/isolated-aba-reduced.json"
```

GPU 없이 원자료를 다시 집계할 수도 있다. 아래 예시는 첫 측정과 동일한 파일 기반 비교를 수행한다.

```bash
archive_root="$dir/results/decode_protected"
raw_replay=$(mktemp -d)
tar -xzf "$archive_root/raw_protected_isolated_reader.tar.gz" -C "$raw_replay"
python -m "$pkg.protected_eval" --raw-root "$raw_replay/isolated-reader-n512-s20261203/online" \
  --confirmation --output "$raw_replay/isolated-n512-reduced.json"
```
