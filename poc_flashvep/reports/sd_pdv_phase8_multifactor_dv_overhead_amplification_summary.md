# SD-PDV Phase VIII — Multi-factor D/V overhead and crossover

## 연구 범위

초기 Target KV 이관과 반복 D/V 실행 전환을 같은 요청에서 비교했다. 큰 전환 시간이 곧바로 원격 통신의 인과 효과라는 가정은 사용하지 않았다. 이번 연구는 배치 선택기나 새 서빙 방식을 구현하지 않는다.

Phase V `589da794f3`, Phase VI `5daa0ab386`, Phase VII `586880a9aaf7`의 실행 경로와 계측 제한을 검토했다. Phase V의 Graph PV/D는 기존 기법의 이식이다. 공식 MineDraft 또는 StarSD의 전체 재현이 아니다. Phase VII의 [통신 요청 CSV](../sd_pdv_phase7/artifacts/communication_requests.csv), [crossover CSV](../sd_pdv_phase7/artifacts/communication_crossover.csv), [물리 전환 CSV](../sd_pdv_phase7/artifacts/physical_edge_pairs.csv), [Online 결과 CSV](../sd_pdv_phase7/artifacts/online_layouts.csv)를 확인했다.

Qwen3-8B와 DFlash·EAGLE3의 이전 checkpoint를 유지했다. BF16, vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1에서 실행했다. Chunked Prefill과 CUDA Graph를 사용했다. APC는 껐다. 물리 GPU는 H100 SXM 80GB다. 실험은 Phase VII에서 분리한 worktree에서 진행했다.

## 비용 정의

| 수준 | 지표 | 해석 |
|---|---|---|
| 1 | 좁은 D/V host 메시지 | 실제 GPU DMA 시간과 다르다. |
| 2 | 식별한 원격 작업 | 물리 경계 안에서 확인한 원격 전용 조율이다. |
| 3 | 반복 D/V non-compute boundary | Phase VII 필드를 유지했다. 미분류 host 작업과 대기가 포함될 수 있다. |
| 4 | 확장 관측 boundary와 별도의 식별 비용 | 초기 원격 작업과 추가 표시 구간을 확인했다. 중복 시간을 빼고 정상 GPU 작업을 제외했다. |
| 5 | 분리의 시스템 효과 | 실제 개입 비교가 없으면 인과 효과를 확정하지 않는다. |

파란색 기본 지표는 `kv_exposed_ms`다. 확장 KV는 확인한 descriptor 전달과 수신 후 재개를 별도로 포함한다. NIXL READ service는 backend가 보고한 값이다. 전체 GPU DMA 시간과 같다고 보지 않는다.

빨간색 기본 지표는 `remote_only_noncommon_gap_ceiling_ms`와 호환된다. Verify 종료에서 Draft 시작까지, Draft 종료에서 다음 Verify 시작까지를 잰다. 관측한 공통 GPU 작업을 뺀다. 관측하지 못한 cycle을 외삽하지 않는다. 같은 shape로 맞춘 Local–Remote 차이는 별도 지표다.

요청별 구간의 합집합을 사용했다. 겹친 GPU와 host 시간을 두 번 세지 않았다. 가장 큰 positive burst 안에서도 같은 규칙을 적용했다. 다른 요청의 GPU 활성은 현재 요청의 정상 compute와 구분했다. 다른 요청이 그 대기를 유발했다는 뜻은 아니다.

전체 규칙은 [비용 정의](../sd_pdv_phase8/cost_definition.md)에 있다. Clean/Profile/Clean의 최대 observer 변화와 Clean drift는 각각 5% 이하다. Median closure는 2% 이하, p95 closure는 5% 이하를 요구한다. 원인이 분류되지 않은 구간도 closure에 남긴다. Closure가 작다고 원인 분해가 완전한 것은 아니다.

같은 prompt hash, 원문 ID와 scheduled ordinal을 대조했다. 실행마다 달라지는 engine request ID는 같은 실행의 host·GPU event를 연결할 때만 사용했다. 양 arm의 상대 도착은 2 μs 이내로 일치해야 한다. 같은 출력 토큰열이 같은 proposal 또는 batch shape를 보장하지 않는다.

## 초기 검증과 반대 사례

### DFlash K15, 2GPU, 1K/1,024

Phase VII에서는 1K/512와 1K/1,024의 초기 KV 및 반복 boundary 중앙값을 비교했다. 1K/512의 비율은 6.31×였다. 1K/1,024의 두 시작에서는 8.26×와 9.16×였다. 다음 Phase VIII 값은 중앙값이 아닌 요청별 평균이다.

Phase VII의 독립 재현 파일을 CPU에서 다시 집계했다. 기존 요청 21건과 같은 shape cycle 694개를 되찾았다. 원자료나 Phase VII 결과를 변경하지 않았다.

Phase VIII의 별도 서버 시작에서는 QPS 1.25, 80건의 고정 출력 조건을 사용했다. 양쪽 모두 5% 계측 관문을 통과했다. 공통 capture의 21건과 cycle 778개를 맞췄다. 다음은 같은 21건의 평균이다.

| 비용 | 값 |
|---|---:|
| 초기 exposed KV | 59.417 ms [57.134, 61.636] |
| 반복 원격 boundary | 614.051 ms [518.783, 720.513] |
| 평균 비용 비율 | 10.335× [8.700, 12.173] |

구간은 실행 내 문서 단위 bootstrap 95% CI다. 반복 boundary는 같은 요청 generation 시간 합의 15.04%였다. 관측 구간 전체가 추가 통신이라는 뜻은 아니다.

### 32K/64 반대 사례

DFlash K15, 2GPU, QPS 0.65의 일반 서빙을 같은 N30 trace로 재실행했다. Native P/DV는 30/30건이 SLO를 충족했다. Graph PV/D는 1/30건이었다.

| 일반 서빙 | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|
| P/DV | 1,917.224 ms | 7.206 ms/token | 2,329.422 ms |
| PV/D | 1,502.417 ms | 96.007 ms/token | 7,523.799 ms |

이 시작에서는 PV/D의 TTFT가 더 낮았다. 이전 Batch-invariant 조건에서 본 TTFT 순서와 다르다. 큰 E2E 격차는 그대로 남았다. 따라서 두 모드의 관측을 한 원인으로 합치지 않는다.

첫 Batch-invariant 물리 재현에서 Native의 TTFT Clean drift는 5.11%였다. E2E observer 변화는 5.17%였다. Graph PV/D의 TTFT observer 변화는 5.23%였다. 이 자료는 12건의 관측 요청을 제공했지만 정식 비교 관문을 통과하지 못했다. 추후 일반 서빙의 TTFT 원인으로 이 값을 대입하지 않는다.

원문을 분리한 N40 Batch-invariant 재측정도 별도로 보존했다. Native의 최대 Clean drift는 5.42%였다. 최대 observer 변화는 5.41%였다. 공통 관측 요청 15건에서 초기 KV 평균은 454.561 ms였다. 반복 boundary 평균은 49.191 ms였다. 확장 관측 boundary 평균은 80.561 ms였다. 세 값은 진단용이다.

이 재측정의 초기 feature payload는 요청당 1,342,177,280 B였다. 초기 원격 call 전체는 평균 1,647.429 ms였다. 관측한 일반 GPU 작업 후 남은 초기 non-compute 구간은 평균 17.312 ms였다. 전체 call을 feature 전송 시간으로 계산하면 과대 계상이다.

### 3GPU LongBench Natural EOS

QPS 6.4의 이전 Poisson trace를 재사용했다. DFlash K15의 일반 서빙에 같은 요청 1,280건을 보냈다. 도착 구간은 205.665초였다. 측정 요청의 고유 원문은 159개다. 세 배치에서 모든 요청이 완료됐다.

| 일반 서빙 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | 토큰/s | SLO 요청 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Native 2P/1DV | 991.563 | 10.402 | 3,735.332 | 1,415.899 | 1,279/1,280 | 6.177 |
| Graph 2PV/1D | 996.356 | 33.070 | 8,342.547 | 1,405.764 | 623/1,280 | 2.993 |
| Native Agg DP3 | 528.278 | 11.911 | 3,093.636 | 1,417.184 | 1,226/1,280 | 5.934 |

Graph PV/D의 처리량은 P/DV보다 0.72% 낮았다. SLO-goodput은 51.54% 낮았다. Graph PV/D의 655건이 burst-gap 조건을 위반했다. 66건이 TPOT 조건을 위반했다. 두 위반 건수에는 중복이 있다. 평균 미완료 요청은 P/DV 9.70건, PV/D 19.16건이었다. 지속적인 backlog 증가의 증거는 이 replay에서 확인하지 못했다.

같은 요청의 PV/D − P/DV generation 차이는 평균 1,626.752 ms였다. 문서 단위 bootstrap 95% CI는 [1,433.022, 1,824.194] ms다. 같은 출력 토큰열의 696쌍에서는 평균 1,039.471 ms [858.532, 1,242.328]였다. 같은 토큰열의 부분집합은 132개 원문을 포함한다. 이 부분집합 결과는 전체 1,280건의 효과 추정값이 아니다.

일반 서빙과 Batch-invariant 계측을 분리했다. Batch-invariant 물리 replay에서는 양 arm의 출력이 1,280/1,280건 일치했다. P/DV의 TTFT Clean drift는 24.58%였다. PV/D는 5.43%였다. 관문을 넘었으므로 해당 물리 계측은 진단 자료다. 일반 서빙에서 관측한 사용자 latency 차이에 이 계측을 직접 적용하지 않는다.

위 진단의 capture 안에서 P/DV만 SLO를 통과한 요청 81건을 확인했다. 각 요청의 가장 긴 burst를 합하면 25,046.188 ms였다. 89.29%는 해당 요청의 mixed Target GPU 작업과 겹쳤다. 순수 Verify와 겹친 비중은 0.27%였다. 9.66%는 기록된 Target blocking 외부였다. 이 구분은 시간 중첩이다. Mixed batch가 지연을 일으켰다는 인과 증거는 아니다.

별도의 일반 모드 물리 replay에서는 양 arm의 각 Clean/Profile/Clean이 1,280/1,280건을 완료했다. P/DV의 profile과 첫 Clean에서 출력 토큰열이 같은 요청은 760/1,280건이었다. PV/D에서는 800/1,280건이었다. P/DV의 최대 observer 변화는 10.32%였다. 출력과 observer 관문을 모두 충족하지 못해 이 trace도 진단으로 분리했다.

| 일반 모드 물리 replay — 진단 | 공통 요청 | Exposed KV 평균 (ms) | 원격 반복 boundary 평균 (ms) | Boundary / KV |
|---|---:|---:|---:|---:|
| Capture 안의 모든 일치 ID | 122 | 182.943 | 220.341 | 1.204× |
| 전체 출력도 일치한 요청 | 71 | 187.158 | 134.285 | 0.717× |

출력이 같은 71쌍에서 증가한 generation 시간은 평균 656.354 ms였다. 증가가 양수인 66쌍에 한해, generation 구간에 들어온 gross boundary의 합은 양수 격차 합의 19.18%였다. 식별한 원격 작업의 비중은 4.19%였다. 이 비율은 진단용 회계값이며 인과적 기여율이 아니다.

같은 shape는 24건에서 cycle 102개를 비교했다. 이 cycle의 원격 Verify GPU 시간 합은 Local의 0.992×였다. 같은 shape에서의 차이가 작다는 증거다. 전체 요청의 Verify batch와 queueing이 같다는 뜻은 아니다. 순수 cycle이 관측된 위치를 다른 위치로 외삽하지 않았다.

## 독립 변수 실험

공통 고정 조건은 8K/512, DFlash K15, 2GPU다. 일반 서빙과 Batch-invariant 모드를 각각 확인했다. 0.85 req/s에서는 양 배치의 네 arm 모두 96/96건을 통과했다. 1.05 req/s의 일반 PV/D는 96/96건을 통과했다. 같은 부하의 Batch-invariant PV/D는 82/96건이었다. 1.2 req/s에서는 각각 96/96건과 66/96건이었다.

0.85 req/s는 두 모드가 모두 통과한 최대 *탐색 부하*다. 포화점 추정값은 아니다. 물리 부하 sweep은 0.20, 0.45, 0.60, 0.70, 0.80 req/s로 등록했다. 일반 모드 1.2 req/s는 별도 자료로 구분한다.

### 출력 길이: 8K 입력에서 관측한 교차

다음은 DFlash K15, 2GPU, 0.85 req/s의 적격 물리 계측이다. 같은 33개 원문이 두 출력 조건에 모두 포함됐다. 각 행은 공통 원문 평균이다.

| 고정 출력 | 초기 KV (ms) | 원격 반복 boundary (ms) | Boundary / KV |
|---|---:|---:|---:|
| 64 tokens | 110.360 | 55.401 | 0.502× |
| 128 tokens | 141.163 | 183.656 | 1.301× |

출력을 64에서 128토큰으로 바꿨을 때 반복 boundary는 평균 128.255 ms 증가했다. 문서 단위 bootstrap 95% CI는 [118.897, 137.560] ms다. 초기 KV도 평균 30.803 ms [15.045, 44.841] 증가했다. 같은 입력에서 KV 노출 시간이 완전히 일정하지 않았다. 측정하지 않은 정확한 교차 길이는 추정하지 않았다.

전체 적격 O64 및 O128 표본에서 KV payload는 각각 요청당 1,375,731,712 B였다. NIXL READ service 평균은 104.114 ms에서 99.751 ms로 바뀌었다. 같은 입력과 payload에서 exposed KV가 증가했다고 raw 전송이 느려진 것은 아니다.

### 입력 길이: 4K/512

DFlash K15, 2GPU, 0.85 req/s의 적격 요청 33건을 비교했다. 초기 KV는 평균 96.358 ms였다. 반복 boundary는 평균 382.956 ms였다. 비용 비율은 3.974× [3.657, 4.303]였다. Gross boundary는 PV/D generation 시간 합의 11.79%였다.

같은 shape의 1,173 cycle에서 원격과 Local의 전환 차이를 집계했다. 33건의 전환 차이 평균은 136.660 ms였다. 이는 같은 shape에서 관측한 차이다. 그 차이를 전부 네트워크 또는 추가 동기화에 배정하지 않는다.

4K와 8K에서 공통 원문 32개를 비교했다. 출력을 512토큰으로 고정했다. 4K에서 8K로 바꿨을 때 초기 KV는 평균 37.771 ms [28.509, 46.045] 증가했다. 반복 boundary는 평균 94.454 ms [62.881, 127.461] 증가했다. 표본의 평균 비율은 3.962×에서 3.550×로 낮아졌다. 두 비용이 함께 증가해도 비율의 방향은 다를 수 있다.

### 자연 acceptance와 라운드 수

8K/512, DFlash K15, 0.85 req/s의 적격 32건을 사용했다. Aggregate acceptance는 19.20%였다. 출력 토큰당 엔진 보고 라운드는 0.2603회였다. 구간의 라운드당 비용은 실제 관측 cycle 수로 나눴다. 엔진 보고 라운드 수와 물리 cycle의 분모는 다르다.

| 자연 acceptance 구간 | 원문 / 요청 | 보고 라운드 평균 | 반복 boundary 평균 (ms) | 관측 cycle당 boundary (ms) |
|---|---:|---:|---:|---:|
| 10–20% | 14/14 | 154.43 | 549.030 | 3.878 |
| 20–30% | 14/14 | 115.14 | 413.894 | 3.905 |

두 구간의 회당 비용은 비슷했다. 더 낮은 acceptance 구간의 누적 비용과 라운드 수는 더 컸다. 요청을 무작위로 acceptance에 배정하지 않았다. 이 관계는 관측 결과다. 다른 구간의 표본은 1–3건이었다. 이 구간을 주 그림의 유의한 추세로 사용하지 않는다.
