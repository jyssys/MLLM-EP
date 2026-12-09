# SD-PDV Motivation Discovery — Qwen3-8B, 2×H100

## 1. 결론

판정은 **HOLD_RUNTIME_FEASIBILITY**다. SD에서도 배치에 따라 첫 토큰과 이후 토큰 지연이 다르게 변한다. 그러나 2GPU Native에서 세 Hybrid 간의 순위 역전이나 강한 기준선 대비 종합 승리를 확인하지 못했다. TTS-PDV 연구를 SD-PDV로 전환하지 않는다.

- **배치 Trade-off는 재현했다.** EAGLE3의 16K/128, 2 req/s, N128에서 P/DV는 Agg보다 TPOT p95를 80.89% 낮췄다. 동일한 세 시작 쌍의 중앙 변화다. TTFT p95는 7.24배였고, SLO goodput은 14.00% 낮았다.
- **Draft-heavy 후보를 관측했다.** Qwen3-0.6B, K5, 1K/512의 한 CUPTI 기록에서 D가 52.44%였다. 계측 영향과 출력 정합성 관문을 넘지 못했다. 정상 서비스의 물리 수요로 채택하지 않는다.
- **P–D 간섭을 별도 재생에서 확인했다.** 두 모델과 KV 예산을 고정했다. Prefill을 함께 실행하자 Draft p95가 53.22→66.25 ms로 늘었다. 이 값은 요청 지연이다. 순수 GPU Kernel Slowdown은 아니다.
- **PV/D는 공식 MineDraft의 Offline Batch로만 실행했다.** 4K/64에서 8/8건을 완료했다. HTTP 실행은 Warm-up 중 실패했다. PD/V의 독립 V Worker는 구현하지 않았다.

영문 Figure와 데이터는 [실험 아카이브](../sd_pdv_motivation_discovery/artifacts/)에 있다. 원자료는 `/home/esjung/external/sd-pdv-discovery-20261210`에 있다.

## 2. 모델, 배치, 측정 방법

Target은 `Qwen/Qwen3-8B`다. BF16과 TP1을 사용했다. Native Runtime은 vLLM `0.32.0+cu129`, V2 Model Runner, NIXL `1.4.1`이다. 모델 Revision은 [설정](../sd_pdv_motivation_discovery/config.py)에 고정했다.

| 방식 | Draft | 주요 K | 실행 경로 |
|---|---|---:|---|
| Target AR | 없음 | — | Target 자기회귀 Decode |
| Independent Draft | Qwen3-0.6B | 5 | 별도 Draft Weight의 자기회귀 제안 |
| EAGLE3 | AngelSlim Qwen3-8B EAGLE3 | 5, 7 | Target Hidden State를 사용하는 자기회귀 제안 |
| DFlash | z-lab Qwen3-8B DFlash-b16 | 7, 15 | Target Context Feature를 사용하는 병렬 블록 제안 |

동일 배치 비교에는 동일한 GPU 쌍과 동일한 Open-loop 도착 Trace를 썼다. 기본 KV 예산은 GPU당 24 GiB다. Chunked Prefill과 CUDA Graph를 유지했다. 단계 비교의 Cache 적중 차이를 줄이기 위해 Core에서는 APC를 껐다. P–D 재생의 Draft는 조건부 Prefix를 준비하기 위해 APC를 켰다.

W1–W5는 실제 LongBench 문서를 요구 길이까지 잘랐다. Padding을 넣지 않았다. 이 경우 출력 길이를 고정했다. W6는 자연 EOS를 허용했다. 어느 경우에도 수락률을 바꾸기 위해 후보를 강제로 거부하지 않았다. N128 확인에는 개발 Manifest에 포함되지 않은 원문 ID를 썼다.

| Workload | 입력/최대 출력 | Native 관측 범위 |
|---|---:|---|
| W1 | 16K / 128 | AR, Independent Draft, EAGLE3, DFlash |
| W2 | 8K / 256 | EAGLE3, DFlash |
| W3 | 4K / 256 | AR, Independent Draft, EAGLE3, DFlash |
| W4 | 1K / 512 | AR, Independent Draft, EAGLE3, DFlash |
| W5 | 1K / 1024 | EAGLE3, DFlash |
| W6 | 실제 입력 분포 / 자연 종료 | AR, Independent Draft, EAGLE3, DFlash |

TTFT는 예정 도착부터 첫 확정 토큰이 도착할 때까지다. TPOT는 첫 토큰 이후 시간을 **확정 출력 토큰 수−1**로 나눈 값이다. Burst Gap은 서로 다른 출력 묶음 사이의 양의 SSE 간격이다. 같은 묶음 안의 0 ms를 GPU 토큰 실행 시간으로 해석하지 않는다.

SLO는 TTFT ≤5 s, TPOT ≤33 ms, 요청별 Burst Gap p95 ≤150 ms다. E2E 마감은 5 s + 최대 출력 토큰 수×33 ms다. 모든 조건과 완료를 함께 요구한다. Goodput의 시간 분모는 첫 도착부터 Drain까지다. 요청 분모에서 실패나 미완료를 빼지 않는다. 이 실험은 지속 가능 최대 QPS를 찾는 실험이 아니다.

## 3. Native Online 및 독립 재시작

아래는 동일 모델, K, GPU 쌍, 도착 Trace를 사용한 N32 관측이다. 표의 배치는 모두 32/32건을 완료했다. p95 단위는 TTFT ms, TPOT ms/token이다. 전체 E2E, Burst, Throughput, SLO는 [CSV](../sd_pdv_motivation_discovery/artifacts/online.csv)에 있다.

| 방법 | W1 Agg TTFT / TPOT | W1 P/DV TTFT / TPOT | W3 Agg TTFT / TPOT | W3 P/DV TTFT / TPOT |
|---|---:|---:|---:|---:|
| AR | 1,006.15 / 29.538 | 3,215.97 / 11.279 | 132.10 / 10.221 | 396.43 / 9.978 |
| Independent Draft K5 | 2,889.65 / 42.782 | 8,283.24 / 28.969 | 301.56 / 20.044 | 1,037.33 / 19.847 |
| EAGLE3 K5 | 1,023.34 / 19.377 | 3,666.36 / 7.594 | 137.02 / 6.855 | 395.19 / 7.058 |
| DFlash K15 | 1,108.64 / 20.605 | 3,518.12 / 9.003 | 134.88 / 5.417 | 419.59 / 5.005 |

**사전 지정한 EAGLE3 K5 확인:** W1은 2 req/s다. W4는 4 req/s다. 2GPU에서 독립 서버를 세 번씩 시작했다. 각 시작은 Agg와 P/DV가 각각 N128을 완료했다. 아래 값은 시작별 p95의 중앙값이다. 개별 시작의 값과 쌍별 변화는 [재현표](../sd_pdv_motivation_discovery/artifacts/paired_confirmation.json)에 있다.

| 조건 | 배치 | TTFT p95 | TPOT p95 | Burst Gap p99 | E2E p95 | 확정 tok/s | SLO goodput |
|---|---|---:|---:|---:|---:|---:|---:|
| W1 | Agg | 1.557 s | 42.492 ms | 304.095 ms | 6.475 s | 281.305 | 1.123 req/s |
| W1 | P/DV | 11.334 s | 8.078 ms | 83.127 ms | 12.081 s | 231.633 | 0.930 req/s |
| W4 | Agg | 57.986 ms | 5.923 ms | 28.478 ms | 3.079 s | 2,150.629 | 4.200 req/s |
| W4 | P/DV | 179.136 ms | 6.157 ms | 19.308 ms | 3.285 s | 2,137.092 | 4.174 req/s |

W1에서는 P/DV의 Prefill RPC p95가 8.37–14.77 s였다. TTFT 증가 대부분이 첫 출력 이전에 발생했다. 이 RPC는 Queue와 Prefill 처리를 함께 포함한다. W1의 P/DV는 세 시작 모두 Agg보다 SLO goodput이 낮았다. 반면 SLO **충족 건수**는 P/DV가 두 시작에서 조금 높았다. 충족 건수만 보면 Drain의 차이를 놓친다.

W4에서는 양쪽이 384/384건씩 SLO를 충족했다. P/DV는 Burst Gap p99에서 개선을 보였다. TTFT, TPOT, 종단 Latency 및 Goodput에서는 우위를 보이지 못했다. 표본은 독립 시작 세 쌍이다. 반복 요청을 독립 품질 표본으로 세지 않았다.

핵심 확인 서버의 JIT 경고는 Warm-up에서 관측됐다. 각 서버 로그를 Cohort의 첫 예정 도착과 마지막 응답에 맞춰 확인했다. 측정 구간에는 해당 JIT 경고가 없었다.

W6의 DFlash N32에서는 P/DV가 TPOT p95 11.745→7.278 ms, E2E p95 3.388→2.652 s를 기록했다. TTFT p95는 498.07→1,055.68 ms였다. 같은 Cohort의 SLO goodput은 3.493→3.711 req/s였다. 한 시작의 Trade-off다. 전체 배치 승리로 해석하지 않는다.

**K 변경 대조:** GPU 6–7의 동일 W4와 도착 Trace에서 DFlash K15→K7은 확정 토큰당 Draft 제안을 3.874→2.035개로 줄였다. Verify 라운드는 4,231→4,762회로 늘었다. TPOT p95는 4.142→4.263 ms였다. EAGLE3 K5→K7의 제안량은 2.169→3.004개였다. GPU 4–5에서 같은 W4 및 도착 Trace를 썼다. 두 대조 모두 K가 바뀌면 라운드 수와 각 라운드의 작업량이 다르게 변함을 보여준다. 물리 수요 비중은 이 Counter만으로 계산하지 않는다.

## 4. 단계별 수요와 간섭

GPU 수요는 GPU별 Kernel 구간을 합집합으로 계산했다. GPU 간 비용은 GPU-s로 합산했다. 한 GPU의 서로 다른 단계에서 겹친 구간, Mixed Batch, Sampling, Draft 초기화, 기타, 미분류 구간을 따로 보존했다. Draft 비중에는 측정된 Draft 초기화와 Feature 처리도 포함했다. DMA는 Kernel 활성 시간에 합산하지 않았다.

후보 분류는 단계 단독 비중 50% 이상, 균형은 각 단계 20–45%, 두 단계 우세는 합 75% 이상이며 각각 25% 이상이다. 아래 수치는 **계측 관문 미통과 진단**이다. 적격 수요 비율이 아니다.

| 실측 진단 | P | D | V | 진단에서 보인 형태 |
|---|---:|---:|---:|---|
| Independent Draft, K5, W4, Agg, 0.32 req/s | 0.65% | 52.44% | 42.26% | Draft-heavy, D+V 후보 |
| EAGLE3, K5, W1, P/DV, 0.70 req/s | 44.10% | 12.15% | 40.81% | P+V 후보 |
| DFlash, K15, W4, P/DV, 0.38 req/s | 2.13% | 17.36% | 74.66% | Verification-heavy 후보 |

표의 나머지 비중은 표시한 Core 세 단계 밖에 있다. 프로파일을 끈 양쪽 대조와 프로파일 실행을 비교했다. P95 TTFT, TPOT, E2E, 확정 Token Throughput의 최대 편차와 비계측 간 변동의 기준은 5%다. 완료와 토큰도 확인했다. 적격 Capture는 0/7개였다. CUDA API를 줄인 Capture 세 개는 Kernel의 단계 연결도 잃었다. 그 시간은 임의로 분배하지 않았다.

EAGLE3 W1의 진단 Capture에서 P GPU는 Draft 초기화 범위의 Kernel 0.329 GPU-s를 실행했다. 따라서 이 Native 배치는 순수한 P 전용 GPU가 아니다. Target Prefill과 Draft 초기화가 있는 Producer다. Decode 측은 반복 Draft 및 Target Verify를 실행한다. 이 경계는 물리 시간과 별도로 확인했다.

**P–D 통제 재생:** GPU 한 대에 두 Native 모델과 같은 KV 예산을 유지했다. P는 실제 16K 입력을 처리했다. D는 실제 확정 Prefix로부터 독립 Draft 5개 토큰을 생성했다. P 1.75 req/s, D 2 req/s다. 단독 전후와 동시 실행에서 각 역할은 32/32건을 완료했다.

| Role | 단독 전후 p95 평균 | 동시 p95 | 변화 |
|---|---:|---:|---:|
| P | 564.42 ms | 583.77 ms | +3.43% |
| D | 53.22 ms | 66.25 ms | +24.47% |

이 대조는 고정 작업의 공존 영향이다. 순수 Kernel 간섭, 실제 단계 Queue의 분리, D–V 순차 의존을 인과적으로 분해하지 않는다. D–V와 P–V의 양방향 단독 대조는 미실시다. Mixed Batch는 일부 Capture에서 보였지만 단독 단계 Slowdown을 계산하지 않았다.

## 5. 수락률, 배치 경계, 정확성

**수락률은 Draft 비용의 대용치가 아니다.** W3 Agg에서 Independent Draft K5는 53.09%를 수락했다. 한 라운드의 평균 수락은 2.654개였다. DFlash K15는 16.10%와 2.415개였다. W3 TPOT p95는 각각 20.044 및 5.417 ms였다. 서로 다른 Draft 모델 및 K의 실측이다. 수락률 차이만의 인과 효과가 아니다.

**같은 입력/출력 길이에서도 반복량이 달랐다.** DFlash K15 Agg의 W4 Held-out 32건에서 실제 요청별 수락 기록을 받았다. 저수락(<10%) 3건은 확정 토큰당 평균 8.057개를 제안했다. 고수락(≥25%) 17건은 2.323개를 제안했다. Verify 라운드/확정 토큰은 각각 0.537과 0.155다. 자연종료 W6의 저수락 16건과 고수락 4건에서도 같은 방향이었다. 사후 관측 집단의 서술 통계다. 물리 D/V 비율 또는 배치 역전의 인과 증거는 아니다.

P/DV에서 Target Weight는 두 장치에 상주한다. 16K/128 N32의 NIXL 집계는 요청당 AR 2.250 GiB, EAGLE3 2.313 GiB, DFlash 2.563 GiB, Independent Draft 4.000 GiB를 기록했다. 이 값은 보고된 Connector Bytes다. NVLink 물리 Byte 또는 계측되지 않은 별도 Hidden-state 전송량으로 해석하지 않는다.

Native P/DV의 최초 실행은 세 Draft 방식 모두 실패했다. Producer에 SD 설정이 없었고 NIXL이 호환성 해시를 거부했다. 호환성 검사를 끄지 않고 동일 SD 설정을 Producer와 Consumer에 적용했다. 이후 세 방식의 HTTP 실행을 관측했다. 별도 GPU의 Draft/Verify KV와 Hidden State를 독립적으로 관리하는 Native 구조는 확인하지 못했다.

**MineDraft:** 공식 [구현](https://github.com/electron-shaders/MineDraft/tree/272c8556797495fe9c9f6a3008337bcd5cc2d031)을 고정했다. vLLM 0.9.2, PyTorch 2.7.0, Transformers 4.53.2를 별도 환경에 설치했다. 패키징, GPU UUID 파싱, KV OOM을 각각 확인했다. 소스 Import, 물리 GPU Index, KV Block Override를 적용했다. 이후 HTTP 서버는 기동했으나 Warm-up에서 출력 처리 `IndexError`가 발생했다. Offline API는 4K/64에서 8/8건을 완료했다. 출력은 최신 Native AR 참조와 5/8건이 일치했다. Runtime과 Batch 차이가 있어 나머지 세 건의 원인을 특정하지 않는다.

현재 Native의 장문 Greedy 비교에서도 완전한 토큰 일치는 입증되지 않았다. W3 N32의 Agg AR 참조와 완전히 일치한 건수는 Independent Draft 15/32, EAGLE3 14/32, DFlash 14/32였다. 모델별 초기 Native 실험의 GPU 쌍은 다르다. 런타임과 배치 숫자 차이를 포함한 개발 대조다. 검증 알고리즘을 변경하지 않았으나, 불일치를 정합성 성공으로 처리하지 않았다. 이 PoC는 확률적 출력 분포 보존을 시험하지 않았다.

별도로 GPU 6–7에서 Batch-invariant Greedy를 실행했다. 4K/64 N16의 동일 입력과 도착 Trace에서 EAGLE3 K5와 DFlash K15가 각각 AR과 16/16건 일치했다. 이 대조는 정확성 확인용이다. 앞의 장문 성능 결과나 확률적 정합성을 소급해 통과시키지 않는다. 숫자 연산과 Batch 차이는 장문 불일치의 가능한 원인이다. 각 불일치의 원인은 확정하지 않았다.

## 6. Six-case 판정 및 선행 연구

| 사례 | 목표 | 결과 |
|---|---|---|
| S1 | P-heavy에서 P/DV 유리 | 장문 TPOT 개선과 TTFT 악화를 반복 관측. 종합 우위 미입증. P-heavy 물리 적격도 미입증. |
| S2 | D+V-heavy에서 P/DV 불리 | Independent Draft의 D+V 진단과 Native 배치 비교를 확보. 적격 물리 수요와 연결한 인과 결론은 미입증. |
| S3 | D-heavy에서 PV/D 유리 | D-heavy 진단 후보 존재. 공식 PV/D Offline 성공. 온라인 성능 대조 미입증. |
| S4 | P+V-heavy에서 PV/D 불리 | EAGLE3 P+V 진단 후보 존재. 동일 방식의 PV/D 온라인 대조 없음. |
| S5 | V-heavy에서 PD/V 유리 | DFlash V-heavy 진단 후보 존재. PD/V 미구현. |
| S6 | P+D-heavy에서 PD/V 불리 | P–D 공존 재생에서 지연 증가. P+D-heavy와 PD/V 온라인 비교 미입증. |

TTS-PDV의 [간섭](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_colocation_interference_summary.md)과 [배치](https://github.com/jyssys/MLLM-EP/blob/eab0177dac9c34272d35fcb0241195993d87125d/poc_flashvep/reports/pdv_intermediate_workload_online_placement.md) 결과의 가설은 일부 이어진다. 모델 상주 구조는 동일하지 않다. TTS에서는 P와 D가 Generator를 공유한다. 여기서는 P와 V가 Target과 연속적인 KV를 공유할 수 있다. SD의 수락 길이는 반복 횟수와 필요 Decode 작업을 함께 바꾼다.

[MineDraft](https://proceedings.mlr.press/v306/tang26w.html)는 서로 다른 두 요청 Batch의 Draft와 Verify를 겹친다. Draft–Verify 분리 자체는 신규성이 아니다. [TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)는 E/P/D 수요와 실행 용량으로 배치를 고른다. 이 PoC는 그 알고리즘을 재현하지 않았다. [vLLM RFC #42109](https://github.com/vllm-project/vllm/issues/42109)는 독립 Draft Server와 여러 Worker의 연결을 제안한다. 설치한 Native 경로에 그 기능이 있다고 가정하지 않았다.

| 질문 | 판정 | 근거 |
|---|---|---|
| Q1. 수요 다양성 | 진단 근거 있음 | P+V, D+V, D-heavy, V-heavy 후보. 적격 통합 물리 수요 판정은 미완료. |
| Q2. 단계 간섭 | 부분 확인 | P–D 고정 재생에서 영향 확인. D–V 및 P–V의 독립 격리는 미실시. |
| Q3. 배치 Crossover | 미입증 | Native 두 구조에서 지표 상충을 확인. 세 Hybrid의 종합 순위 역전은 미확인. |
| Q4. 강한 기준선 개선 | 미입증 | 15% TPOT 개선은 있었으나 TTFT 및 SLO 회귀를 막지 못함. MineDraft 온라인 비교 불가. |
| Q5. 일반화 | Native 특성만 확인 | EAGLE3와 DFlash 모두 Native Agg 및 P/DV 실행. 분리 Draft의 비교는 Offline Independent Draft에 한정. |
| Q6. SD 고유 기회 | 후보 있음 | 수락 길이, KV 전송, Draft 초기화가 실제로 관측됨. 별도 최적 배치를 만든다는 인과 증거는 없음. |

## 7. 다음 실험과 보존

우선 동일 Runtime에서 **Independent Draft의 PV/D 온라인 정합성**을 확보한다. Agg와 P/DV에 같은 입력, 같은 K, 같은 도착 Trace를 적용한다. 최소 두 부하에서 적격 결과를 확보하기 전에는 3/4GPU Worker Allocation을 시작하지 않는다.

그다음 자연종료 Workload를 고정해 Draft 수락 길이만 다른 코호트를 비교한다. 한 GPU의 P/V Weight 및 KV 공유와 두 GPU의 Draft–Verify Overlap을 각각 분리한다. 부하 또는 Rank 차이 없이 실제 이득이 생기는지 확인한다.

이번 결과와 미실행 범위는 별도 브랜치에 보존했다. TTS-PDV Method IV는 이전 체크포인트에 보류 상태로 남겼다. 기존 작업의 실험 디스패처 및 후속 대기 작업을 재개하지 않았다.

Native Online 68개 Arm에서 3,328건을 완료했다. Correctness-only 실행과 계측 대조는 이 집계에서 제외했다. 종료한 GPU 예약 33건의 합은 3.317 GPU-hours다. 실패한 명령도 포함한다. 이 값은 Kernel 활성 시간과 다르다. GPU 0–7의 승인된 버너에서 복구 후 실제 토큰 생성을 확인했다.
