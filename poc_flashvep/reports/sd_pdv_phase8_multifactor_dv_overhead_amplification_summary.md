# SD-PDV Phase VIII — Multi-factor D/V overhead and crossover

## 핵심 결과

- **비용 교차:** 8K 입력의 공통 원문 33개에서 출력을 64→128토큰으로 늘리면 반복 D/V boundary / 초기 KV 비율이 0.502×→1.301×로 바뀌었다. 1K/1,024 held-out의 45건에서는 7.793× [7.316, 8.287]였다. 4K/1,024에서는 6.034× [5.653, 6.442]였다.
- **원인 분리:** 1K/1,024 held-out에서 gross boundary는 평균 491.894 ms였다. 직접 식별한 원격 작업은 92.555 ms였다. 두 값은 다르다. 후자는 같은 요청의 양수 E2E 격차 합의 15.39%였다. 최초 계측 범위 밖의 원격 작업은 확인했지만 절대 규모는 작았다.
- **반대 영역:** 32K/64, 0.34 req/s에서는 초기 KV 324.047 ms가 반복 boundary 131.518 ms보다 컸다. 같은 요청에서 PV/D의 generation은 평균 1,337.527 ms 더 길었다. 이 격차의 대부분을 통신으로 분류할 근거는 없었다.
- **실제 지속 부하:** 새 원문의 3GPU LongBench에서 P/DV는 1,278/1,280건, PV/D는 779/1,280건이 SLO를 충족했다. Goodput은 6.170 및 3.741 req/s였다. 일반 서빙에서 이 차이는 재현됐다. 같은 부하에서 물리 비용을 귀속하는 것은 별도의 계측 관문을 요구한다.
- **Runtime 민감도:** 동일 PV/D에서 global batch 토큰 상한을 8,192→4,096으로 낮췄다. SLO-goodput은 원래 압력 trace에서 2.963→5.807 req/s, 독립 held-out에서 3.863→5.883 req/s로 증가했다. 두 비교에서 burst gap은 줄었지만 E2E p95는 개선되지 않았다. Held-out Native의 goodput은 6.177 req/s였다. 이 개입은 추가 통신을 줄였다는 증거가 아니다.

## 연구 범위

초기 Target KV 이관과 반복 D/V 실행 전환을 같은 요청에서 비교했다. 큰 전환 시간이 곧바로 원격 통신의 인과 효과라는 가정은 사용하지 않았다. 이번 연구는 배치 선택기나 새 서빙 방식을 구현하지 않는다.

Phase V `589da794f3`, Phase VI `5daa0ab386`, Phase VII `586880a9aaf7`의 실행 경로와 계측 제한을 검토했다. Phase V의 Graph PV/D는 기존 기법의 이식이다. 공식 MineDraft 또는 StarSD의 전체 재현이 아니다. Phase VII의 [통신 요청 CSV](../sd_pdv_phase7/artifacts/communication_requests.csv), [crossover CSV](../sd_pdv_phase7/artifacts/communication_crossover.csv), [물리 전환 CSV](../sd_pdv_phase7/artifacts/physical_edge_pairs.csv), [Online 결과 CSV](../sd_pdv_phase7/artifacts/online_layouts.csv)를 확인했다.

Qwen3-8B와 DFlash·EAGLE3의 이전 checkpoint를 유지했다. BF16, vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1에서 실행했다. Chunked Prefill과 CUDA Graph를 사용했다. APC는 껐다. 물리 GPU는 H100 SXM 80GB다. 장치 0–7의 각 GPU pair에서 `nvidia-smi topo -m`은 NV18을 보고했다. 다른 연결에서 같은 비용이 나온다고 가정하지 않는다. 실험은 Phase VII에서 분리한 worktree에서 진행했다.

Target은 `b968826d9c46dd6066d109eabc6255188de91218`이다. DFlash는 `9b41424b7109f9c5413454f481b09a82b85333f4`다. EAGLE3는 `9629dfce7a4a10564dd48d3e5485c3976095653c`다. GPU pair와 서버별 옵션은 실행 계획에 남겼다.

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

모든 부하는 open loop다. 한 요청의 SLO에는 정상 완료, TTFT ≤5 s, TPOT ≤33 ms/token, positive burst-gap p95 ≤150 ms가 필요하다. E2E 기한은 5 s + 허용 출력 토큰 수 ×33 ms다. 실패 및 미완료 요청도 분모에 남겼다. Joint attainment 90%를 채택했다. 85%와 95%는 별도 표에 기록했다.

공통 부하 탐색의 두 arm은 모두 90% 관문과 완료율 100%를 통과해야 한다. 중앙 측정 구간의 완료 처리율은 제공 부하의 85% 이상이어야 한다. 진행 중 요청 수의 추세는 max(0.12, 0.07 × QPS) req/s 이하여야 한다. 이 탐색 결과는 정확한 포화점이 아니다.

## 초기 검증과 반대 사례

### DFlash K15, 2GPU, 1K/1,024

Phase VII에서는 1K/512와 1K/1,024의 초기 KV 및 반복 boundary 중앙값을 비교했다. 1K/512의 비율은 6.31×였다. 1K/1,024의 두 시작에서는 8.26×와 9.16×였다. 다음 Phase VIII 값은 중앙값이 아닌 요청별 평균이다.

Phase VII의 독립 재현 파일을 CPU에서 다시 집계했다. 기존 요청 21건과 같은 shape cycle 694개를 되찾았다. 원자료나 Phase VII 결과를 변경하지 않았다.

Phase VIII의 별도 서버 시작에서는 QPS 1.25, 80건의 고정 출력 조건을 사용했다. 양쪽 모두 5% 계측 관문을 통과했다. 양 arm에서 각각 80/80건이 같은 TP1 Target AR와 전 토큰 일치했다. 공통 capture의 21건과 cycle 778개를 맞췄다. 다음은 같은 21건의 평균이다.

| 비용 | 값 |
|---|---:|
| 초기 exposed KV | 59.417 ms [57.134, 61.636] |
| 반복 원격 boundary | 614.051 ms [518.783, 720.513] |
| 평균 비용 비율 | 10.335× [8.700, 12.173] |

구간은 실행 내 문서 단위 bootstrap 95% CI다. 반복 boundary는 같은 요청 generation 시간 합의 15.04%였다. 관측 구간 전체가 추가 통신이라는 뜻은 아니다.

독립 서버 시작과 새 원문으로 이 조건을 다시 검사했다. Held-out 원문은 discovery 원문과 겹치지 않는다. GPU 0과 1에서 128건을 실행했다. 양 arm 모두 128/128건이 같은 TP1 Target AR와 전 토큰 일치했다. 첫 시작의 Native active profile은 CUDA 오류로 종료했다. 두 번째 시작은 양 arm이 물리 관문을 통과했다. 최대 observer 변화는 P/DV 2.42%, PV/D 3.63%였다. 최대 Clean drift는 각각 1.24%, 0.87%였다.

공통 capture는 25개 원문의 45건이다. 같은 shape cycle은 1,525개다. 초기 KV는 평균 63.123 ms였다. 반복 boundary는 491.894 ms였다. 평균 비용 비율은 7.793× [7.316, 8.287]였다. 문서 단위 95% CI는 실행 간 변동을 포함하지 않는다. 반복 boundary는 generation 시간 합의 14.24%였다. 확장 관측 비용은 502.839 ms였다. 구조적으로 식별한 원격 작업은 92.555 ms였다. 확장 관측 비용에서 미분류 구간은 410.284 ms였다. 미분류 시간을 원격 전송으로 재분류하지 않는다.

Held-out의 aggregate acceptance는 43.90%였다. 엔진의 출력 토큰당 라운드는 0.1328회였다. 이 실행에서 보고한 후보 포함 Verify frame 쌍 중 순수 경계를 잴 수 있었던 비율은 요청 평균 94.35%였다. Discovery와 새 원문은 문서, GPU pair, acceptance가 다르다. 두 시작의 boundary 차이를 acceptance 하나에 귀속하지 않는다.

Held-out 45건의 반복 boundary는 Verify→Draft 294.156 ms와 Draft→Verify 197.738 ms의 합이다. 같은 요청에서 PV/D − P/DV는 TTFT −87.444 ms, TPOT +0.673 ms/token, generation +688.764 ms, E2E +601.340 ms였다. 모두 matched mean이다. Generation 및 E2E 차이는 두 경우 모두 45건에서 양수였다.

Generation 시간 안으로 자른 gross boundary는 두 배치의 양수 generation 격차 합의 70.85%였다. 같은 shape에 한정한 전환 차이는 18.65%였다. Generation 안에서 식별한 원격 작업은 13.25%였다. E2E 안에서 식별한 작업은 양수 E2E 격차 합의 15.39%였다. 이 값은 관측된 회계 비율이다. 동일 범위를 가진 독립 원인들이 아니므로 더하지 않는다.

피한 KV 비용도 반영했다. 식별한 원격 작업 평균 92.555 ms에서 P/DV 확장 KV 평균 69.631 ms를 빼면 22.924 ms다. 이는 같은 요청의 양수 E2E 격차 합의 3.81%다. 이 계산도 순수 전송의 인과적 효과가 아니다.

Collector 설정을 바꾼 동일 held-out N128 재측정 두 건도 보존했다. 첫 재측정의 PV/D TPOT Clean drift는 5.53%였다. 둘째의 PV/D TPOT observer 변화는 5.28%였다. 두 실행에서 5% 기준을 낮추지 않았다. 같은 held-out 원문의 물리 확인은 네 번의 시작 중 한 번을 통과했다. 별도의 discovery 시작과 peer-control 시작도 적격이다. Peer-control은 같은 GPU 예산을 썼지만 context cap과 전송 경로가 달랐다.

### 32K/64 반대 사례

Phase VI의 별도 Batch-invariant 실행에서 TTFT p95는 P/DV 3,037.303 ms, PV/D 7,818.680 ms였다. SLO 통과는 각각 29/30건과 0/30건이었다. Phase VII의 다른 물리 실행에서는 완전한 요청 3건만 있었다. 초기 KV와 반복 boundary의 중앙값은 444.685 ms 및 56.725 ms였다. 두 이전 실행을 같은 표본으로 합치지 않았다.

DFlash K15, 2GPU, QPS 0.65의 일반 서빙을 같은 N30 trace로 재실행했다. Native P/DV는 30/30건이 SLO를 충족했다. Graph PV/D는 1/30건이었다.

| 일반 서빙 | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|
| P/DV | 1,917.224 ms | 7.206 ms/token | 2,329.422 ms |
| PV/D | 1,502.417 ms | 96.007 ms/token | 7,523.799 ms |

이 시작에서는 PV/D의 TTFT가 더 낮았다. 이전 Batch-invariant 조건에서 본 TTFT 순서와 다르다. 큰 E2E 격차는 그대로 남았다. 따라서 두 모드의 관측을 한 원인으로 합치지 않는다.

첫 Batch-invariant 물리 재현에서 Native의 TTFT Clean drift는 5.11%였다. E2E observer 변화는 5.17%였다. Graph PV/D의 TTFT observer 변화는 5.23%였다. 이 자료는 12건의 관측 요청을 제공했지만 정식 비교 관문을 통과하지 못했다. 추후 일반 서빙의 TTFT 원인으로 이 값을 대입하지 않는다.

원문을 분리한 N40 Batch-invariant 재측정도 별도로 보존했다. Native의 최대 Clean drift는 5.42%였다. 최대 observer 변화는 5.41%였다. 공통 관측 요청 15건에서 초기 KV 평균은 454.561 ms였다. 반복 boundary 평균은 49.191 ms였다. 확장 관측 boundary 평균은 80.561 ms였다. 세 값은 진단용이다.

이 재측정의 초기 feature payload는 요청당 1,342,177,280 B였다. 초기 원격 call 전체는 평균 1,647.429 ms였다. 관측한 일반 GPU 작업 후 남은 초기 non-compute 구간은 평균 17.312 ms였다. 전체 call을 feature 전송 시간으로 계산하면 과대 계상이다.

같은 0.65 req/s의 별도 원문 N80 일반 서빙에서도 TTFT 순서와 generation 손실이 재현됐다. 첫 Clean의 TTFT p95는 P/DV 1,887.393 ms, PV/D 1,496.065 ms였다. TPOT p95는 각각 6.839와 74.294 ms/token이었다. SLO를 통과한 요청은 80/80건과 1/80건이었다.

이 일반 모드 capture에서 Target의 exportable feature buffer 쓰기를 처음 구분했다. 완전한 관측 요청 28건에서 평균은 0.932 ms였다. 범위는 Target GPU 내부의 관측 쓰기다. 요청당 1,342,177,280 B가 다른 GPU에 도달하는 시간은 아니다. Peer-copy endpoint는 확인하지 못했다. 초기 호출 전체 1,304.328 ms 중 1,275.732 ms는 관측한 공통 GPU 작업과 겹쳤다. 남은 초기 구간은 평균 28.596 ms였다. 그중 원격 전용으로 구분한 관측 구간은 평균 4.668 ms였다.

위 물리 시간은 진단용이다. PV/D TPOT observer 변화는 20.75%였다. 두 프로파일 arm의 전체 토큰열은 51/80건만 같았다. 이 자료는 초기 호출 전체를 전송으로 분류할 수 없음을 보여준다. 일반 서빙의 TTFT 차이를 정량적으로 설명하는 적격 비교는 아니다.

0.34 req/s에서는 초기 작업만 표시한 Batch-invariant 대조가 물리 관문을 통과했다. 같은 TP1 Target AR와 각 arm의 64/64건이 전 토큰 일치했다. 최대 observer 변화는 P/DV 4.48%, PV/D 1.32%였다. 최대 Clean drift는 각각 2.14%, 0.70%였다. 공통 capture는 13개 원문의 13건이다. 같은 shape cycle은 369개다.

이 13건에서 초기 exposed KV는 평균 324.047 ms였다. 반복 D/V boundary는 131.518 ms였다. 비율은 0.406×였다. 확장 비용은 P/DV 393.588 ms, PV/D 161.476 ms였다. 두 비용의 확장 정의에서도 초기 KV가 더 컸다. 첫 Clean에서 SLO를 통과한 요청은 P/DV 64/64건과 PV/D 25/64건이다. 이 부하는 PV/D의 공통 SLO 적격 영역이 아니다.

P/DV의 NIXL READ는 요청당 5,502,926,848 B였다. Backend service 평균은 311.027 ms였다. 4K 및 8K 입력 결과와는 부하와 출력 길이가 다르다. 이 32K 점은 0.85 req/s 입력 sweep에 합치지 않았다.

1,342,177,280 B의 초기 feature payload를 다시 관측했다. 초기 원격 call은 평균 1,539.526 ms였다. 전체 call은 첫 token 이전에 있었다. 평균 1,513.640 ms(98.32%)는 해당 요청의 공통 GPU 작업과 겹쳤다. 관측한 초기 non-compute는 25.887 ms였다. 그중 초기 protocol은 3.418 ms였다. Target의 exportable feature buffer 쓰기는 평균 0.921 ms였다. 기존 반복·초기 구간 및 공통 GPU와 겹치는 부분을 뺀 추가 원격 GPU 구간은 0.689 ms였다. 이 측정은 순수 GPU 간 DMA 지연이 아니다.

같은 13건의 PV/D − P/DV 평균 TTFT는 −429.877 ms였다. Generation은 +1,337.527 ms였고 E2E는 +907.485 ms였다. TTFT 안에서 P/DV의 KV 의존과 descriptor 처리 구간은 평균 387.414 ms였다. Generation 안에서는 PV/D의 mixed Target GPU 구간이 평균 1,108.660 ms 더 관측됐다. 이는 같은 요청에 연결한 시간이다. Mixed batch가 그 차이를 인과적으로 유발했다는 뜻은 아니다.

Generation 격차 합에서 관측한 gross boundary는 9.32%였다. 직접 식별한 원격 작업은 1.78%였다. 두 비율 모두 generation 창 안의 겹치지 않는 구간을 사용했다. 이 낮은 부하에서는 초기 feature 전송 또는 반복 통신만으로 generation 손실을 설명할 수 없다. 이 값을 .65 req/s의 일반 서빙에 대입하지 않는다.

### 계측 실패와 재측정

1K/512 입력 축과 1K/1,024 첫 N128 confirmation의 Native P/DV에서 active profile 중 CUDA launch failure가 발생했다. 해당 Clean은 완료했다. 이후의 HTTP 연결 실패는 서버 종료 뒤에 발생했다. CUDA 오류의 원인은 확정하지 않았다. Capture가 없는 요청에서 물리 시간을 0으로 채우지 않았다.

EAGLE3 K3와 K5의 Batch-invariant PV/D에서는 기본 반복의 observer 허용치를 넘었다. K7에서는 PV/D가 관문을 통과했다. 같은 K의 P/DV TTFT Clean drift는 5.35%였다. 첫 세 K를 적격 배치 대조로 합치지 않았다. 별도의 0.60 req/s, 긴 warm-up과 짧은 capture로 세 K를 다시 시험했다.

### 3GPU LongBench Natural EOS

QPS 6.4의 이전 Poisson trace를 재사용했다. DFlash K15의 일반 서빙에 같은 요청 1,280건을 보냈다. 도착 구간은 205.665초였다. 측정 요청의 고유 원문은 159개다. 세 배치에서 모든 요청이 완료됐다.

| 일반 서빙 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | 토큰/s | SLO 요청 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Native 2P/1DV | 991.563 | 10.402 | 3,735.332 | 1,415.899 | 1,279/1,280 | 6.177 |
| Graph 2PV/1D | 996.356 | 33.070 | 8,342.547 | 1,405.764 | 623/1,280 | 2.993 |
| Native Agg DP3 | 528.278 | 11.911 | 3,093.636 | 1,417.184 | 1,226/1,280 | 5.934 |

Graph PV/D의 처리량은 P/DV보다 0.72% 낮았다. SLO-goodput은 51.54% 낮았다. Graph PV/D의 655건이 burst-gap 조건을 위반했다. 66건이 TPOT 조건을 위반했다. 두 위반 건수에는 중복이 있다. 평균 미완료 요청은 P/DV 9.70건, PV/D 19.16건이었다. 지속적인 backlog 증가의 증거는 이 replay에서 확인하지 못했다.

낮은 두 부하에서도 같은 3GPU 구성의 일반 서빙을 비교했다. QPS 3.2의 도착 구간은 308.896초였다. P/DV는 960/960건, PV/D는 926/960건을 통과했다. Goodput은 각각 3.093 및 2.979 req/s였다. QPS 4.8의 도착 구간은 205.930초였다. P/DV는 959/960건, PV/D는 803/960건을 통과했다. Goodput은 각각 4.623 및 3.860 req/s였다. 두 낮은 부하에서 PV/D의 TTFT p95는 더 낮았다. TPOT 및 E2E p95는 더 높았다. 이것은 일반 서빙의 관측이다. 반복 D/V 경계가 같은 방향으로 변했는지는 별도의 물리 관문이 필요하다.

같은 낮은 부하 trace의 Agg DP3도 비교했다. 3.2 req/s에서는 956/960건과 3.082 req/s를 기록했다. 4.8 req/s에서는 948/960건과 4.574 req/s를 기록했다. 두 경우 모두 Agg의 TTFT 및 E2E p95가 다른 두 배치보다 낮았다. 이 비교에서도 TTFT와 SLO-goodput의 순서는 같지 않았다.

같은 요청의 PV/D − P/DV generation 차이는 평균 1,626.752 ms였다. 문서 단위 bootstrap 95% CI는 [1,433.022, 1,824.194] ms다. 같은 출력 토큰열의 696쌍에서는 평균 1,039.471 ms [858.532, 1,242.328]였다. 같은 토큰열의 부분집합은 132개 원문을 포함한다. 이 부분집합 결과는 전체 1,280건의 효과 추정값이 아니다.

Held-out 일반 서빙은 이전 압력 bank와 겹치지 않는 원문 50개를 사용했다. 이전과 같은 QPS 6.4, 도착 구간 205.665초, GPU 예산 3대를 유지했다. 세 배치에서 1,280/1,280건이 완료됐다.

| Held-out 일반 서빙 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) | 토큰/s | SLO 요청 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Native 2P/1DV | 939.292 | 9.363 | 3,478.596 | 1,501.256 | 1,278/1,280 | 6.170 |
| Graph 2PV/1D | 904.457 | 26.623 | 7,248.938 | 1,472.540 | 779/1,280 | 3.741 |
| Native Agg DP3 | 535.445 | 9.874 | 2,811.251 | 1,520.490 | 1,239/1,280 | 5.995 |

Held-out PV/D의 TTFT p95는 P/DV보다 낮았다. 토큰 처리량은 1.91% 낮았다. SLO-goodput은 39.37% 낮았다. P/DV만 SLO를 통과한 500건 중 499건에서 PV/D가 burst-gap 기준을 위반했다.

PV/D − P/DV의 요청별 generation 차이는 전체에서 평균 1,358.296 ms [1,061.766, 1,662.217]였다. 같은 출력 토큰열을 낸 811쌍에서는 평균 838.402 ms [635.191, 1,082.727]였다. 같은 출력 쌍은 49개 원문을 포함한다. Held-out에서도 같은 방향을 확인했다. 이 결과는 통신의 인과 효과를 식별하지 않는다.

일반 서빙과 Batch-invariant 계측을 분리했다. Batch-invariant 물리 replay에서는 양 arm이 각각 1,280/1,280건에서 같은 TP1 Target AR와 전 토큰 일치했다. P/DV의 TTFT Clean drift는 24.58%였다. PV/D는 5.43%였다. 두 값 모두 5%보다 커서 해당 물리 계측은 진단 자료다. 일반 서빙에서 관측한 사용자 latency 차이에 이 계측을 직접 적용하지 않는다.

위 진단의 capture 안에서 P/DV만 SLO를 통과한 요청 81건을 확인했다. 각 요청의 가장 긴 burst를 합하면 25,046.188 ms였다. 89.29%는 해당 요청의 mixed Target GPU 작업과 겹쳤다. 순수 Verify와 겹친 비중은 0.27%였다. 9.66%는 기록된 Target blocking 외부였다. 이 구분은 시간 중첩이다. Mixed batch가 지연을 일으켰다는 인과 증거는 아니다.

별도의 일반 모드 물리 replay에서는 양 arm의 각 Clean/Profile/Clean이 1,280/1,280건을 완료했다. P/DV의 profile과 첫 Clean에서 출력 토큰열이 같은 요청은 760/1,280건이었다. PV/D에서는 800/1,280건이었다. P/DV의 최대 observer 변화는 10.32%였다. 출력과 observer 관문을 모두 충족하지 못해 이 trace도 진단으로 분리했다.

| 일반 모드 물리 replay — 진단 | 공통 요청 | Exposed KV 평균 (ms) | 원격 반복 boundary 평균 (ms) | Boundary / KV |
|---|---:|---:|---:|---:|
| Capture 안의 모든 일치 ID | 122 | 182.943 | 220.341 | 1.204× |
| 전체 출력도 일치한 요청 | 71 | 187.158 | 134.285 | 0.717× |

출력이 같은 71쌍에서 증가한 generation 시간은 평균 656.354 ms였다. 증가가 양수인 66쌍에 한해, generation 구간에 들어온 gross boundary의 합은 양수 격차 합의 19.18%였다. 식별한 원격 작업의 비중은 4.19%였다. 이 비율은 진단용 회계값이며 인과적 기여율이 아니다.

같은 shape는 24건에서 cycle 102개를 비교했다. 이 cycle의 원격 Verify GPU 시간 합은 Local의 0.992×였다. 같은 shape에서의 차이가 작다는 증거다. 전체 요청의 Verify batch와 queueing이 같다는 뜻은 아니다. 순수 cycle이 관측된 위치를 다른 위치로 외삽하지 않았다.

Held-out 일반 모드의 물리 replay도 진단으로만 보존했다. 두 arm의 profile 사이에서 748/1,280건의 전체 토큰열이 일치했다. Native의 최대 Clean drift와 observer 변화는 10.05%와 5.29%였다. 공통 비용이 있는 113건에서는 KV와 반복 boundary의 평균이 191.752 및 228.950 ms였다. 두 profile의 전체 출력도 같은 74건에서는 평균 188.677 및 147.376 ms였다. 이 부분집합의 비용 비율은 0.781×였다.

Held-out에서 같은 shape의 109개 cycle을 비교한 Verify kernel 시간 합의 비율은 Remote/Local 1.034×였다. 출력이 같은 양수 generation 격차 표본에서 식별한 원격 작업은 격차 합의 5.02%였다. 해당 비율의 분모는 69건이다. 두 수치는 모두 진단용이다. 일반 서빙의 전체 손실을 설명하는 계수로 사용하지 않는다.

더 짧은 kernel-only capture로 Batch-invariant 부하 세 점을 다시 시도했다. 3.2 req/s의 Native 첫 Clean은 640/640건을 완료했다. Active profile에서 decode Engine이 CUDA launch failure로 종료됐다. 뒤의 stop-profile HTTP 500은 Engine 종료 뒤에 발생했다. 해당 원인의 위치는 확정하지 못했다. 4.8 req/s의 Native TPOT Clean drift는 8.31%였다. 6.4 req/s의 Native TTFT Clean drift와 observer 변화는 15.43%와 31.86%였다. 같은 부하의 PV/D TTFT observer 변화도 14.27%였다. 이 세 점은 적격 물리 부하 곡선을 만들지 못했다.

6.4 req/s에서 full-activity collector와 더 긴 warm-up 출력을 쓴 마지막 재측정을 완료했다. 측정 입력, 도착 trace, GPU 및 SD 조건을 유지했다. Batch-invariant 양 arm은 각각 1,280/1,280건이 같은 TP1 AR와 전 토큰 일치했다. 그러나 Native의 TTFT Clean drift는 21.94%, observer 변화는 26.81%였다. PV/D의 해당 두 값은 5.64%, 6.58%였다. 공통 capture의 요청은 64건이었다. 같은 shape의 비교 cycle은 7개였다. 이 계측도 진단으로만 남겼다. 더 긴 warm-up과 full-activity 수집은 고부하 변동 문제를 해결하지 못했다.

## 독립 변수 실험

공통 고정 조건은 8K/512, DFlash K15, 2GPU다. 일반 서빙과 Batch-invariant 모드를 각각 확인했다. 0.85 req/s에서는 양 배치의 네 arm 모두 96/96건을 통과했다. 1.05 req/s의 일반 PV/D는 96/96건을 통과했다. 같은 부하의 Batch-invariant PV/D는 82/96건이었다. 1.2 req/s에서는 각각 96/96건과 66/96건이었다.

0.85 req/s는 두 모드가 모두 통과한 최대 *탐색 부하*다. 포화점 추정값은 아니다. 물리 부하 sweep은 0.20, 0.45, 0.60, 0.70, 0.80 req/s로 등록했다. 일반 모드 1.2 req/s는 별도 자료로 구분한다.

물리 비용은 두 profile의 capture 안에서 요청 생애가 모두 끝난 경우에만 맞췄다. Capture 밖의 요청에 비용을 외삽하지 않았다. 이 방식은 긴 tail 요청을 덜 포함할 수 있다. 전체 서빙 metric은 모든 예정 요청을 분모에 둔다.

물리 비교 76건을 회계 대상으로 확인했다. 72건에 요청별 표를 만들었다. 그중 27건이 계측 및 같은 TP1 AR 기준을 통과했다. 나머지 45건은 진단 자료다. 별도 4건은 물리 cohort 또는 연결 자료가 부족했다. 이 4건은 회계를 보류했다.

### 출력 길이: 8K 입력에서 관측한 교차

다음은 DFlash K15, 2GPU, 0.85 req/s의 적격 물리 계측이다. 같은 33개 원문이 두 출력 조건에 모두 포함됐다. 각 행은 공통 원문 평균이다.

| 고정 출력 | 초기 KV (ms) | 원격 반복 boundary (ms) | Boundary / KV |
|---|---:|---:|---:|
| 64 tokens | 110.360 | 55.401 | 0.502× |
| 128 tokens | 141.163 | 183.656 | 1.301× |

출력을 64에서 128토큰으로 바꿨을 때 반복 boundary는 평균 128.255 ms 증가했다. 문서 단위 bootstrap 95% CI는 [118.897, 137.560] ms다. 초기 KV도 평균 30.803 ms [15.045, 44.841] 증가했다. 같은 입력에서 KV 노출 시간이 완전히 일정하지 않았다. 측정하지 않은 정확한 교차 길이는 추정하지 않았다.

전체 적격 O64 및 O128 표본에서 KV payload는 각각 요청당 1,375,731,712 B였다. NIXL READ service 평균은 104.114 ms에서 99.751 ms로 바뀌었다. 같은 입력과 payload에서 exposed KV가 증가했다고 raw 전송이 느려진 것은 아니다.

O256의 짧은 capture 재측정도 통과했다. 공통 원문 15개에서 KV는 평균 131.604 ms였다. 반복 boundary는 250.526 ms였다. 비율은 1.904× [1.591, 2.360]였다. 각 요청의 같은 shape를 포함한 cycle은 합계 403개였다. 첫 O256 capture는 observer 관문을 통과하지 못해 이 표본에 합치지 않았다.

같은 8K 입력과 0.85 req/s에서 O1,024도 물리 관문을 통과했다. 공통 capture의 요청은 29건이었다. 초기 KV 평균은 134.643 ms였다. 반복 boundary 평균은 556.614 ms였다. 비율은 4.134× [3.695, 4.650]였다. Gross boundary는 generation 시간 합의 9.84%였다. 별도로 식별한 원격 작업은 평균 124.516 ms였다. 같은 shape의 전환 차이 평균은 60.318 ms였다.

4K 입력의 별도 고정 출력 비교에서도 증가를 확인했다. DFlash K15, 0.85 req/s, 같은 2GPU에서 29개 원문이 공통이었다. 출력 512→1,024토큰에서 boundary는 평균 171.194 ms [149.888, 203.262] 증가했다. 초기 KV 변화는 −3.300 ms [−7.706, 0.645]였다. 같은 29개 원문의 평균 비용 비율은 3.964×에서 5.942×로 증가했다.

관측 cycle은 요청당 98.69개에서 140.48개로 증가했다. 같은 표본의 cycle당 boundary는 3.876 ms에서 3.941 ms로 증가했다. 관측 증가분 171.194 ms 중 cycle 수 항은 161.970 ms다. Cycle당 관측 시간 항은 9.224 ms다. 두 항은 같은 관측 합을 분해한 것이다. 누락 cycle을 보간하지 않았고 인과 비율도 아니다.

4K/1,024의 전체 적격 capture는 39개 원문이다. 각 arm에서 96/96건이 같은 TP1 AR와 일치했다. 초기 KV는 평균 92.793 ms였다. 반복 boundary는 559.959 ms였다. 비율은 6.034× [5.653, 6.442]였다. 해당 boundary는 generation 시간 합의 12.63%였다. Aggregate acceptance는 39.49%였다.

### 입력 길이: 4K/512

DFlash K15, 2GPU, 0.85 req/s의 적격 요청 33건을 비교했다. 초기 KV는 평균 96.358 ms였다. 반복 boundary는 평균 382.956 ms였다. 비용 비율은 3.974× [3.657, 4.303]였다. Gross boundary는 PV/D generation 시간 합의 11.79%였다.

같은 shape의 1,173 cycle에서 원격과 Local의 전환 차이를 집계했다. 33건의 전환 차이 평균은 136.660 ms였다. 이는 같은 shape에서 관측한 차이다. 그 차이를 전부 네트워크 또는 추가 동기화에 배정하지 않는다.

4K와 8K에서 공통 원문 32개를 비교했다. 출력을 512토큰으로 고정했다. 4K에서 8K로 바꿨을 때 초기 KV는 평균 37.771 ms [28.509, 46.045] 증가했다. 반복 boundary는 평균 94.454 ms [62.881, 127.461] 증가했다. 표본의 평균 비율은 3.962×에서 3.550×로 낮아졌다. 두 비용이 함께 증가해도 비율의 방향은 다를 수 있다.

각 입력의 전체 적격 표본에서 NIXL READ payload는 요청당 687,865,856 B와 1,375,731,712 B였다. Backend READ service 평균은 각각 61.859 ms와 99.955 ms였다. Exposed KV에는 그 외 의존 구간도 포함된다.

같은 0.85 req/s에서 16K/512의 Batch-invariant PV/D는 첫 Clean의 96/96건을 완료했다. SLO를 통과한 요청은 0/96건이었다. 32K/512의 N32 탐색에서 P/DV는 4/32건, PV/D는 1/32건을 통과했다. 0.40 req/s에서 P/DV는 32/32건, PV/D는 1/32건을 통과했다. 네 arm 모두 완료율은 100%였다. 이 점들을 공통 지속 부하 축의 승리 사례로 사용하지 않는다.

이 결과를 근거로 16K/1,024의 0.85 req/s 예약을 GPU 점유 전에 취소했다. 4K/1,024 arm은 유지했다. 16K 및 32K는 낮은 부하를 별도로 탐색했다. 다른 부하의 결과를 입력 길이만의 효과로 해석하지 않는다.

0.40 req/s의 고정 출력 512토큰에서 같은 GPU 5·6으로 8K와 16K를 비교했다. 각 입력의 양 arm에서 각각 48/48건의 전체 출력이 같은 TP1 AR와 일치했다. 양쪽 Clean은 SLO와 대기열 관문을 통과했다. 전체 capture에서 같은 shape로 맞춘 cycle은 각각 856개와 346개였다.

공통 원문 10개의 평균에서 exposed KV는 137.736→208.958 ms였다. 차이는 +71.222 ms [25.574, 121.444]였다. 반복 D/V boundary는 510.395→692.388 ms였다. 차이는 +181.992 ms [114.318, 250.978]였다. Boundary/KV 비율은 3.706×→3.314×였다. 비용 절대값과 비용 비율의 방향은 달랐다.

각 입력의 전체 적격 표본에서 NIXL READ payload는 1,375,731,712→2,751,463,424 B였다. Backend READ 평균은 100.183→171.108 ms였다. 공통 원문의 관측 cycle은 요청당 134.6→179.7회였다. 회당 평균은 3.792→3.853 ms였다. 더 긴 입력은 모델에 주는 문맥도 바꾼다. KV payload는 두 배였지만, 반복 비용의 변화를 전송량 하나로 설명할 수 없다.

낮은 부하에서 16K/1,024는 적격 계측을 얻었다. DFlash K15, 2GPU, 0.40 req/s다. 양 arm 모두 48/48건이 SLO를 통과했다. 각각 같은 TP1 AR와 48/48건의 전체 토큰열이 일치했다. 공통 13개 원문에서 KV 평균은 234.200 ms였다. 반복 boundary 평균은 926.285 ms였다. 두 평균의 비율은 3.955× [3.382, 4.893]였다. 이 boundary는 generation 시간 합의 8.88%였다. 확장 KV와 확장 boundary의 비율은 3.573×였다. 이 점은 별도 0.40 req/s 결과다. 0.85 req/s 곡선을 채우는 점으로 쓰지 않았다.

### 자연 acceptance와 라운드 수

8K/512, DFlash K15, 0.85 req/s의 적격 32건을 사용했다. Aggregate acceptance는 19.20%였다. 출력 토큰당 엔진 보고 라운드는 0.2603회였다. 구간의 라운드당 비용은 실제 관측 cycle 수로 나눴다. 엔진 보고 라운드 수와 물리 cycle의 분모는 다르다.

| 자연 acceptance 구간 | 원문 / 요청 | 보고 라운드 평균 | 반복 boundary 평균 (ms) | 관측 cycle당 boundary (ms) |
|---|---:|---:|---:|---:|
| 10–20% | 14/14 | 154.43 | 549.030 | 3.878 |
| 20–30% | 14/14 | 115.14 | 413.894 | 3.905 |

두 구간의 회당 비용은 비슷했다. 더 낮은 acceptance 구간의 누적 비용과 라운드 수는 더 컸다. 요청을 무작위로 acceptance에 배정하지 않았다. 이 관계는 관측 결과다. 다른 구간의 표본은 1–3건이었다. 이 구간을 주 그림의 유의한 추세로 사용하지 않는다.

### 부하: 0.60 및 0.70 req/s의 공통 원문

같은 8K/512, DFlash K15의 적격 물리 표본에서 원문 22개를 맞췄다. 0.60→0.70 req/s에서 초기 KV는 평균 42.657 ms 감소했다. 문서 단위 bootstrap 95% CI는 [−54.142, −31.172] ms였다. 반복 boundary는 평균 25.221 ms 증가했다. 그 95% CI는 [−33.403, 81.860] ms로 0을 포함했다.

두 조건의 비율은 2.252×와 3.244×였다. 큰 비율 변화만으로 D/V boundary가 부하와 함께 빠르게 증가했다고 결론내리지 않는다. 관측 cycle당 평균은 2.910 ms에서 3.153 ms였다. 실제 관측 cycle 수의 변화와 회당 비용의 변화를 분리해 기록했다.

0.70→0.80 req/s에서는 공통 원문 24개를 맞췄다. 반복 boundary는 평균 84.885 ms [51.050, 118.003] 증가했다. Exposed KV는 평균 10.617 ms [0.047, 22.825] 증가했다. cycle당 boundary는 3.101 ms에서 3.839 ms로 증가했다. 반면 기록한 actor queue는 호출당 0.084 ms에서 0.083 ms였다. 두 방향의 좁은 메시지는 호출당 0.395 ms에서 0.436 ms였다. 이 범위에서는 반복 boundary의 증가를 단순 메시지 또는 actor queue 증가만으로 설명하지 못한다.

요청당 관측 cycle은 125.83개에서 123.75개로 줄었다. 두 항으로 분해하면 cycle count 항은 −6.460 ms였다. Cycle당 관측 비용 항은 +91.345 ms였다. 두 항의 합은 관측 증가분과 일치한다. 이 분해는 측정된 곱의 항등식이다. 인과적 비용 비율이 아니다.

0.20 req/s의 짧은 capture 재측정은 적격이다. 공통 원문 9개에서 초기 KV는 평균 111.731 ms였다. 반복 boundary는 520.368 ms였다. 평균 비용 비율은 4.657× [3.819, 5.481]였다. 각 arm은 같은 TP1 AR와 전 토큰 일치했다.

같은 9개 원문의 0.20→0.60 req/s 비교에서 반복 boundary는 평균 201.634 ms 감소했다. 95% CI는 [−229.138, −173.586] ms였다. 초기 KV는 평균 51.181 ms [32.906, 66.699] 증가했다. 이 표본에서 관측 cycle당 boundary는 3.949 ms에서 2.519 ms로 감소했다. 부하 효과는 이 sweep에서 단조롭지 않았다. 0.45 req/s는 적격 점이 없어 0.20과 0.60 사이를 보간하지 않았다.

출력 길이 × 부하의 2×2 대조는 네 점이 모두 적격이어야 한다. QPS 0.20의 O128은 재측정에서도 PV/D TPOT observer 변화가 8.67%였다. QPS 0.80의 O1,024도 첫 실행과 재측정에서 계측 관문을 통과하지 못했다. 0.70 req/s를 쓴 보조 대조도 네 점을 채우지 못했다. 이 대조에서 추가 증폭의 부호나 크기를 확정하지 않는다.

### Speculation length: DFlash K7와 K15

8K/512, 0.85 req/s, GPU 5와 6에서 K만 바꿨다. 두 arm의 warm-up 출력 cap은 512토큰이었다. 양 K 모두 물리 관문과 같은 TP1 AR 관문을 통과했다.

| 적격 전체 capture | K7 | K15 |
|---|---:|---:|
| 공통 요청 | 22 | 23 |
| Aggregate acceptance | 30.78% | 19.69% |
| 보고 라운드 / 확정 토큰 | 0.3184 | 0.2554 |
| 확정 토큰 / 보고 라운드 | 3.141 | 3.915 |
| 관측 cycle당 boundary (ms) | 2.921 | 3.993 |
| 반복 boundary 평균 (ms) | 434.922 | 479.663 |
| 초기 KV 평균 (ms) | 137.933 | 130.535 |
| 반복 boundary / KV | 3.153× | 3.675× |
| 관측 반복 feature 및 응답 (B/token) | 104,832 | 168,546 |

같은 22개 원문의 K7→K15 비교에서 누적 boundary는 평균 35.049 ms [3.846, 66.202] 증가했다. 초기 KV 변화는 −5.568 ms [−18.277, 8.194]였다. 관측 cycle 수 항은 −91.472 ms였다. Cycle당 시간 항은 +126.521 ms였다. 이 두 항은 회계상의 분해다. K15에서 수락 비율은 더 낮았지만 한 라운드의 확정 토큰은 더 많았다. Cycle 수가 줄어도 회당 경계 비용이 커지면 누적 시간이 늘 수 있다.

### Speculation length: EAGLE3 K3/K5/K7

EAGLE3의 세 K는 모두 H100 GPU 5와 6에서 비교했다. 조건은 8K/512, 0.60 req/s다. 세 설정 모두 물리 관문을 통과했다. 각 arm에서 96/96건이 같은 TP1 Target AR와 일치했다. 이 부하는 위 DFlash의 0.85 req/s와 다르다. 표의 수치를 알고리즘 간 K-only 효과로 해석하지 않는다.

| 적격 전체 capture | K3 | K5 | K7 |
|---|---:|---:|---:|
| 공통 요청 | 11 | 13 | 11 |
| Aggregate acceptance | 39.90% | 27.10% | 19.64% |
| 보고 라운드 / 확정 토큰 | 0.4553 | 0.4243 | 0.4210 |
| 관측 cycle당 boundary (ms) | 4.406 | 3.845 | 4.392 |
| 초기 KV 평균 (ms) | 141.147 | 128.998 | 130.565 |
| 반복 boundary 평균 (ms) | 952.133 | 777.668 | 874.344 |
| 반복 boundary / KV | 6.746× | 6.029× | 6.697× |
| 관측 반복 feature 및 응답 (B/token) | 44,852 | 62,757 | 83,003 |

같은 11개 원문에서 K3→K5의 반복 boundary 변화는 평균 −130.708 ms [−210.336, −62.162]였다. K5→K7의 변화는 +52.919 ms [−22.108, 140.935]였다. 두 번째 CI는 0을 포함했다. EAGLE3의 누적 boundary가 K에 따라 단조롭게 늘었다고 볼 수 없다. 같은 shape로 맞춘 cycle은 K3/K5/K7에서 각각 13/54/44개였다. 표의 큰 gross boundary를 같은 shape의 Local 대비 전체 추가 비용으로 해석하지 않는다.

DFlash K × 부하 대조에서는 0.20 및 0.80 req/s에서 K7의 물리 비교가 모두 관문을 통과하지 못했다. K15의 적격 결과와 K7 진단 자료를 합쳐 상호작용을 계산하지 않았다.

## Input × output: 같은 GPU pair의 2×2 대조

GPU 3과 4에서 DFlash K15, 0.85 req/s를 고정했다. 4K/8K 입력과 512/1,024토큰 출력의 네 점이 모두 적격이었다. 각 점은 공통 SLO 탐색 기준을 충족했다. 아래 값은 네 capture에 공통인 28개 원문의 평균이다.

| 입력 | 출력 | Exposed KV (ms) | 반복 boundary (ms) | 보고 라운드 | 관측 cycle |
|---|---:|---:|---:|---:|---:|
| 4K | 512 | 96.367 | 380.661 | 102.79 | 98.07 |
| 4K | 1,024 | 93.088 | 552.180 | 146.82 | 140.11 |
| 8K | 512 | 132.193 | 473.279 | 132.86 | 122.00 |
| 8K | 1,024 | 134.691 | 432.076 | 185.04 | 171.32 |

출력 512→1,024토큰에서 4K의 boundary는 171.519 ms 늘었다. 8K에서는 41.203 ms 줄었다. 두 변화의 차이인 8K 효과 − 4K 효과는 −212.722 ms [−248.666, −179.618]였다. 8K의 보고 라운드와 관측 cycle은 모두 늘었다. 그러나 관측 cycle당 boundary는 약 3.88→2.52 ms로 줄었다.

이 결과는 같은 하드웨어에서 측정한 반대 상호작용이다. 출력이나 라운드 수만으로 누적 경계를 예측할 수 없다. 이 표는 실제 관측 cycle만 사용한다. 어떤 kernel 또는 host 작업이 회당 차이를 만들었는지는 이 요인 대조만으로 확정할 수 없다.

## 확장 회계: Peer-control PV/D

DFlash K15, 2GPU, 1K/1,024, 1.25 req/s의 peer-control 경로에서 물리 관문을 통과했다. 프로파일 양 arm의 전체 출력 토큰열은 96/96건 일치했다. 공통 capture는 25개 원문의 요청 33건이다. 같은 shape의 cycle은 1,037개다.

| 같은 33건의 평균 | 시간 |
|---|---:|
| P/DV exposed KV | 63.269 ms |
| PV/D 반복 boundary | 532.002 ms |
| P/DV 확장 KV | 69.919 ms |
| PV/D 확장 관측 boundary | 543.337 ms |
| PV/D 식별 원격 작업 | 95.121 ms |
| 반복 경계 외부의 식별 원격 작업 | 6.315 ms |

Gross Level 3 / exposed KV는 8.409× [7.846, 8.932]였다. 두 확장 관측 비용의 비율은 7.771×였다. 반복 boundary 시간 합은 generation 시간 합의 15.02%였다. 식별한 원격 작업은 이 총량보다 작다.

기존 반복 경계에 없던 확장 관측 구간 11.336 ms를 분리했다. 초기 관측 non-compute 5.683 ms, 추가 GPU/copy 구간 0.226 ms, 외부 조율 5.426 ms다. 이는 서로 겹치지 않는 확장 관측 구간이다. 식별 원격 작업 95.121 ms에 11.336 ms를 다시 더하지 않는다. 추가 GPU/copy는 기록한 원격 전용 연산 구간이다. 순수 inter-GPU DMA 시간은 아니다.

Sender-event의 반복 blocking 합집합은 요청당 평균 2,033.243 ms였다. 그중 일반 Verify GPU가 평균 1,801.481 ms(88.60%)였다. Mixed Target GPU는 127.775 ms(6.28%)였다. 기타 공통 Target GPU는 87.545 ms(4.31%)였다. 미분류는 16.244 ms(0.80%)였다. 관측한 blocking 전체를 D/V 추가 통신으로 해석하지 않는다.

이 구간에서 PV/D − P/DV generation 차이는 평균 725.237 ms였다. 33건 모두 차이가 양수였다. Gross boundary는 양수 격차 합의 73.36%였다. 같은 shape의 전환 차이 합은 17.54%였다. Generation 안에서 식별한 원격 작업은 12.93%였다. 이 세 값은 범위가 다른 회계 비율이다. 합산하지 않는다.

첫 mapped-host capture는 Clean drift 관문에 실패했다. 독립 N128 대조에서도 PV/D TPOT Clean drift가 mapped-host 5.30%, peer-control 5.35%였다. 두 대조에서 각 arm의 Clean/Profile/Clean 전체 토큰열은 일치했다. 토큰 일치만으로 계측 변동을 없앨 수는 없다. 한 번의 적격 peer-control 결과로 큰 반복 경계가 남을 수 있음을 확인했다. 두 transport 간 절감량과 순수 DMA 비용은 확정하지 못했다.

## Runtime 설정에 따른 streaming 차이

기존 압력 bank에서 3GPU Graph 2PV/1D를 독립적으로 다시 시작했다. 각 실행은 DFlash K15, 6.4 req/s, 1,280건, 205.665초 도착 구간을 사용했다. 도착과 prompt는 같았다. 배치를 바꾸지 않았다. 아래 비교는 일반 서빙이다.

| Graph 2PV/1D | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) | 토큰/s | SLO 요청 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference, 8,192-token budget | 992.417 | 33.389 | 245.287 | 8,172.440 | 1,407.098 | 615/1,280 | 2.963 |
| Zero merge window | 990.420 | 32.580 | 245.829 | 7,887.446 | 1,407.684 | 637/1,280 | 3.067 |
| 4,096-token budget | 998.516 | 34.032 | 141.357 | 8,181.976 | 1,404.659 | 1,206/1,280 | 5.807 |

4,096-token 설정은 `max_num_batched_tokens`를 바꾼 것이다. Prefill chunk만 바꾸는 순수 대조가 아니다. 원격 전송이나 동기화 코드도 바꾸지 않았다. Burst-gap p95는 103.930 ms 낮아졌다. TPOT p95는 0.643 ms/token 높았다. E2E p95와 토큰 처리량은 비슷했다.

같은 전체 출력 토큰열을 낸 748쌍에서도 요청별 burst-gap p95의 평균 차이는 −34.887 ms [−39.300, −30.685]였다. Generation 평균 차이는 +16.307 ms [2.291, 29.335]였다. 이 실행에서는 더 빠르게 끝난 것이 아니라 출력 간격이 달라졌다. 관측한 SLO-goodput은 2.963에서 5.807 req/s로 늘었다. 이 결과는 D/V 물리 전환 시간이 줄었다는 증거가 아니다. 동일 원격 배치의 streaming SLO가 Runtime 설정에 민감하다는 증거다.

독립 재검증은 GPU 5–7과 held-out 원문 50개를 사용했다. 세 arm은 같은 arrival trace를 받았다. QPS는 6.4, 도착 구간은 205.665초였다. 각 arm에서 1,280/1,280건이 완료됐다.

| Held-out 일반 서빙 | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst-gap p95 (ms) | E2E p95 (ms) | 토큰/s | SLO 요청 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 2P/1DV | 938.955 | 9.593 | 85.476 | 3,501.716 | 1,497.223 | 1,279/1,280 | 6.177 |
| Graph 2PV/1D, 8,192 | 883.339 | 25.403 | 238.836 | 6,942.343 | 1,466.422 | 804/1,280 | 3.863 |
| Graph 2PV/1D, 4,096 | 888.285 | 30.115 | 138.133 | 7,229.899 | 1,504.420 | 1,225/1,280 | 5.883 |

Held-out의 두 PV/D 설정에서 SLO-goodput은 52.29% 증가했다. 4,096-token 설정은 95.70%가 SLO를 통과했다. 그러나 Native보다 goodput이 4.76% 낮았다. PV/D의 TPOT와 E2E p95도 여전히 Native보다 높았다.

같은 전체 출력 토큰열을 낸 695쌍은 원문 45개를 포함한다. 요청별 burst-gap p95의 평균 차이는 −19.387 ms [−24.611, −13.836]였다. Generation과 E2E의 평균 차이는 각각 +35.638 ms [15.371, 55.974]와 +52.416 ms [31.945, 72.854]였다. 같은 출력을 비교해도 스트리밍 간격은 개선됐지만 완료는 빨라지지 않았다. 이 대조는 Runtime 설정과 관련된 SLO 개선이다. 순수 transfer, 추가 GPU 작업, 또는 scheduler 대기 중 어느 구간이 바뀌었는지는 측정하지 않았다.

## 연구 질문에 대한 답

1. **Input과 초기 KV.** 0.85 req/s의 4K→8K 비교에서 exposed KV가 평균 37.771 ms [28.509, 46.045] 늘었다. 별도 0.40 req/s의 8K→16K 비교에서는 71.222 ms [25.574, 121.444] 늘었다. 각 대조에서 READ payload는 두 배였다. Exposed 비용은 부하와 의존 대기의 영향도 받았다.
2. **Output과 누적 D/V.** 8K의 64→128토큰에서 공통 원문의 boundary가 평균 128.255 ms 늘었다. 4K의 512→1,024토큰에서는 171.194 ms 늘었다. 4K 대조의 증가 대부분은 더 많은 관측 cycle에 대응했다.
3. **QPS 효과.** 0.70→0.80 req/s에서는 D/V가 KV보다 더 많이 늘었다. 0.20→0.60에서는 D/V가 줄고 KV는 늘었다. 전체 부하 범위에서 단조로운 증폭을 입증하지 않았다.
4. **Acceptance와 실제 라운드.** 10–20%의 자연 acceptance 구간은 20–30%보다 보고 라운드와 누적 경계가 컸다. 관측 cycle당 경계는 비슷했다. Acceptance를 무작위로 조절하지 않았다.
5. **K의 영향.** DFlash의 K15는 K7보다 토큰당 라운드가 적었지만 회당 관측 경계는 더 컸다. EAGLE3는 K3→K5에서 누적 경계가 줄었다. K5→K7의 증가 방향은 확정하지 못했다.
6. **큰 비용 교차 영역.** 2GPU DFlash 1K/1,024의 discovery는 10.335×였다. 새 원문에서 7.793×를 재현했다. 4K/1,024에서도 6.034×였다. 16K/1,024의 적격 별도 부하에서는 배율보다 큰 절대 경계 926.285 ms를 확인했다.
7. **대표 조건.** Held-out 대표 조건은 Qwen3-8B, DFlash K15, 1,024 입력 및 1,024 출력 토큰, 1.25 req/s, 2GPU다. Aggregate acceptance는 43.90%였다. 확정 토큰당 보고 라운드는 0.1328회였다.
8. **기존 경계 밖 비용.** 일부는 실제로 있었다. 독립 범위의 구간 시간을 중복 없이 더했다. 기존 경계가 순수 추가 오버헤드의 상한이라는 뜻은 아니다.
9. **추가 항목.** 초기 feature staging과 관련 host protocol을 확인했다. 별도 Target GPU의 exportable buffer 쓰기도 확인했다. Peer-control 예시의 경계 밖 식별 작업은 평균 6.315 ms였다. 32K/64 적격 예시의 추가 GPU 구간은 평균 0.689 ms였다.
10. **Blocking의 정상 GPU 비중.** 적격 peer-control 예시에서 정상 Verify 88.60%, mixed Target 6.28%, 기타 공통 Target 4.31%였다. 32K/64의 초기 호출에서는 98.32%가 같은 요청의 공통 GPU 작업과 겹쳤다. 이를 통신 지연으로 세지 않았다.
11. **확장 비용 절대값.** 1K/1,024 held-out의 확장 관측 boundary는 평균 502.839 ms였다. 식별한 원격 작업은 92.555 ms였다. 16K/1,024, 0.40 req/s의 확장 관측 boundary는 952.087 ms였다.
12. **확장 KV 대비 배율.** 대칭적으로 확장한 값에서 1K/1,024 held-out은 약 7.22×였다. 16K/1,024, 0.40 req/s는 3.573×였다. 32K/64, 0.34 req/s는 약 0.410×였다.
13. **3GPU LongBench의 영향.** 일반 서빙에서 TPOT와 E2E 격차를 재현했다. 일반 모드의 물리 계측은 observer 허용치와 출력 일치 기준을 통과하지 못했다. 이 trace로 실제 격차에서 통신이 설명하는 비율을 확정하지 않는다.
14. **32K/64 반대 사례.** 일반 서빙에서 이전 TTFT 순서는 재현되지 않았다. PV/D는 generation 때문에 늦게 끝났다. 별도 0.34 req/s 계측에서는 PV/D의 generation 창에 mixed Target GPU 시간이 크게 관측됐다. 동일 창의 식별 원격 작업은 generation 격차 합의 1.78%였다.
15. **최적화 경로.** 적격 peer-control PV/D에서도 1K/1,024 반복 boundary는 평균 532.002 ms였다. Global token budget 제어의 burst SLO 개선은 held-out에서 재현됐다. 이 두 결과를 전송 비용 감소의 인과 대조로 합치지 않는다.
16. **논문에서 쓸 수 있는 주장.** 반복 실행 경계가 일회성 KV보다 커지는 평가 범위와 반대 영역을 제시할 수 있다. 빨간색을 순수 네트워크 비용으로 이름 바꾸면 안 된다. 관측된 격차 전체를 분리의 불가피한 비용으로 주장할 근거도 없다.

## 가설별 판정

- **`CONDITIONAL_DV_BOUNDARY_MOTIVATION`.** 적격 2GPU DFlash의 독립 재현과 EAGLE3의 K sweep에서 큰 gross boundary를 확인했다. 반대로 32K/64에서는 KV가 더 컸다. 부하와 K에 대한 단조성도 성립하지 않았다. 2×2 대조에서 입력과 출력의 결합 효과는 양의 증폭이 아니었다. 큰 비율을 순수 전송 지연으로 해석하지 않는다.
- **`GO_EXTENDED_DV_SEPARATION_ACCOUNTING` — 관측 범위만.** 기존 반복 경계 밖에서 원격 전용 buffer 쓰기와 protocol 처리를 확인했다. 중복과 정상 GPU 작업을 제거했다. 이 부분은 작았다. 확장 관측 범위가 사용자 latency의 주요 원인이라는 판정은 아니다.
- **`HOLD_MEASUREMENT` — 3GPU 일반 서빙의 인과 귀속.** 강한 실제 SLO 차이는 관측했다. 물리 계측의 observer 또는 출력 일치가 기준을 만족하지 않았다. 진단 표에서 작은 식별 비율이 나왔다고 통신의 영향이 없다고 결론내리지 않는다.

설계 동기는 다음 주장으로 제한한다. *Recurrent D/V execution boundaries can exceed a one-time KV handoff, even when their identifiable remote-only portion is much smaller.* 부하, 출력 길이, 수락 행동과 실행 배치가 관측 비용을 바꾼다. PV/D의 사용자 SLO도 Runtime 설정에 크게 의존할 수 있다.

## 재현과 결과 파일

- [계측 규칙](../sd_pdv_phase8/cost_definition.md)과 [실행 및 분석 방법](../sd_pdv_phase8/README.md)
- [2×3 통합 Figure, PDF](../sd_pdv_phase8/artifacts/figures/19_motivation_composite.pdf)와 [PNG](../sd_pdv_phase8/artifacts/figures/19_motivation_composite.png)
- [전체 Figure HTML](../sd_pdv_phase8/artifacts/figures/index.html)과 [서빙 결과 필터](../sd_pdv_phase8/artifacts/figures/online_serving.html)
- [Sustained serving](../sd_pdv_phase8/artifacts/figures/16_sustained_longbench.pdf), [Runtime budget 민감도](../sd_pdv_phase8/artifacts/figures/26_budget_streaming_sensitivity.pdf), [32K/64 TTFT 분해](../sd_pdv_phase8/artifacts/figures/17_long_input_ttft.pdf)
- [요청별 비용](../sd_pdv_phase8/artifacts/communication_requests.csv), [비용 교차](../sd_pdv_phase8/artifacts/communication_crossover.csv), [상호작용](../sd_pdv_phase8/artifacts/interaction_results.csv), [물리 관문](../sd_pdv_phase8/artifacts/qualification_receipts.json)
- [GPU 예약](../sd_pdv_phase8/artifacts/gpu_reservations.csv), [실행 옵션](../sd_pdv_phase8/artifacts/registered_plans.json), [원자료 SHA-256](../sd_pdv_phase8/artifacts/raw_sha256.tsv)
- [GPU 복원 확인](../sd_pdv_phase8/artifacts/burner_final.json)과 [기존 작업 보존 확인](../sd_pdv_phase8/artifacts/preservation_final.json)

원자료 경로는 `/home/esjung/external/sd-pdv-phase8-20261212`다. 서버 로그, 실패 기록, CUPTI 활동, host event 및 원본 토큰 정합성 자료는 그 경로에 남겼다. Git에는 10,111개 원자료 파일의 SHA-256과 집계·재현 코드를 넣었다. Figure 26종은 PNG와 벡터 PDF로 제공한다. Prompt 및 출력 토큰 payload는 Git에 넣지 않았다. 그림의 빈 칸은 적격 실측이 없음을 뜻한다. 이를 추정값으로 채우지 않았다.

첫 GPU 예약부터 마지막 측정 종료까지 7.50시간이 걸렸다. 시작한 GPU 예약은 45건이다. 측정·준비·실패를 포함한 실험 점유는 52.155 GPU-hours였다. Burner 전환까지 포함한 총 예약은 52.245 GPU-hours였다. 이는 GPU kernel 활성 시간과 다르다. 같은 물리 GPU의 실험 예약 중복은 없었다.

기존 checkout과 Phase VII의 HEAD 및 Git index SHA-256은 바뀌지 않았다. TTS-PDV Method IV의 `a80c1bba119`, `resume_batch.json` 해시 및 세 보류 프로세스 상태도 유지했다. GPU 0–7에서 승인된 burner 세션을 복원했다. 복원 확인을 시작한 뒤 각 GPU에서 새 토큰 생성 기록을 확인했다.
