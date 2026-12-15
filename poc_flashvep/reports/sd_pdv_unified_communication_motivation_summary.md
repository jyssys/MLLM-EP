# SD-PDV — Unified Communication Characterization

## 핵심 결론

**총 전송량이 더 작아도, 요청이 반복해서 다른 GPU의 실행을 기다리면 Expanded boundary가 더 클 수 있다. 다만 이 역전은 PV/D의 필연적인 결과가 아니다.** Phase VIII의 actor 구현에서는 역전이 발생했다. 이번 Graph PV/D는 별도의 직접 packed peer 경로다. 두 구현의 결과를 같은 선으로 연결하지 않는다.

이번 실험은 새로운 최적화 방법을 제안하지 않았다. 비교 대상은 Phase XIII의 KV-only Prefill을 적용한 Native P/DV, 기존 Graph PV/D Embedding ON, 그리고 동일한 Graph PV/D에서 복제본만 제거한 Embedding OFF다.

## 대표 조건: 새 세 경로의 직접 비교

DFlash K15, 1K 입력, 1,024 token 고정 출력, 1.25 req/s다. GPU 4–5에서 각 경로의 전체 출력 40/40건이 독립 TP1 Target AR과 일치했다. 공통 캡처에 완전히 들어오고 전송 기록이 연결된 38건, 문서 25개를 그림 7–9에 사용했다. 세 경로 모두 Nsight 계측 관문을 통과했다. 관측 영향의 최댓값은 P/DV 0.66%, ON 0.68%, OFF 1.54%였다. P/DV의 node-level 캡처는 11.10%로 실패했다. CUDA Graph 단위의 더 가벼운 캡처를 사용했다.

GPU 0–1의 별도 OFF 실행은 Target AR과 6/40건만 일치했다. 초기 GPU 4–5 OFF와 이후 같은 쌍의 확인 실행은 40/40건이 일치했다. 불일치 원인을 확정하지 못했다. GPU 0–1 결과는 Diagnostic으로 남겼다. 전체 GPU 쌍에서 OFF의 정합성이 확보됐다는 주장은 하지 않는다.

### 통신량과 통신 횟수

MB는 1,000,000 B다. 통신량과 횟수는 요청당 평균이다. P/DV의 Target/Draft KV 분리는 등록된 36개 Target layer, 5개 Draft layer와 공통 page 크기로 나눈 계산이다. 총 READ bytes와 READ 횟수는 NIXL에서 직접 기록했다.

| 항목 | P/DV | PV/D ON | PV/D OFF |
|---|---:|---:|---:|
| Target KV (MB) | 150.995 | Local | Local |
| Draft KV (MB) | 20.972 | Local | Local |
| Initial Target features (MB) | Local | 41.943 | 41.943 |
| Repeated Target features (MB) | Local | 90.819 | 90.733 |
| Draft proposal IDs (B) | Local | 16,749 | 16,734 |
| Embedding vectors (MB) | 0 | 0 | 1.142 |
| 관측한 제어 및 정렬 데이터 (B) | UNMEASURED | 72,280 | 72,215 |
| 측정한 전체 payload (MB) | **171.966** | **132.851** | **133.907** |
| 논리적 방향 전달 횟수 | **1.000** | **279.158** | **278.895** |
| Transport 제출 횟수, 요청 참여 기준 | 1.000 READ | 279.158 peer 제출 | 278.895 peer 제출 |
| 공유 제출을 나눈 횟수, 요청당 | 1.000 | 76.342 | 76.250 |
| 물리 복사 횟수, 요청 참여 기준 | **2,624.000** | **279.158** | **278.895** |
| 물리 복사 레코드의 분담 payload (MB) | 171.966 | 132.489 | 133.545 |
| CUDA stream-wait 제출 횟수 | UNMEASURED | 558.316 | 557.789 |
| 실제 blocking dependency 횟수 | UNMEASURED | UNMEASURED | UNMEASURED |
| 장치 복사 interval union (ms) | 9.948 | 2.247 | 2.265 |
| 요청별 물리 link bytes | UNMEASURED | UNMEASURED | UNMEASURED |
| Expanded boundary, 평균 ms [95% CI] | **69.087 [67.669, 70.540]** | **22.999 [21.355, 24.581]** | **28.555 [26.468, 30.534]** |
| TTFT p95 (ms) | 202.361 | 104.584 | 105.149 |
| TPOT p95 (ms/token) | 3.645 | 3.841 | 3.845 |
| E2E p95 (ms) | 3,923.462 | 4,017.528 | 4,034.557 |
| Streaming SLO 충족 | 38/38 | 38/38 | 38/38 |
| Streaming SLO-goodput (requests/s) | 1.163 | 1.165 | 1.164 |

하나의 READ에는 2,624개 descriptor가 있었다. 독립적으로 관측한 장치 복사도 2,624건이었다. Descriptor 수를 복사 횟수로 대체한 값이 아니다. 각 요청의 READ 구간을 연결했고, 40/40건에서 장치 복사 바이트 합과 NIXL 보고값이 정확히 일치했다. PV/D는 논리적 전달이 더 잦았지만, 실제 저수준 복사 횟수는 더 적었다. CUDA stream-wait API는 프레임당 2회 기록됐다. 이 횟수는 GPU가 실제로 멈춘 횟수나 시간을 뜻하지 않는다.

공유 전송에 여러 요청이 참여할 수 있다. 참여 횟수는 해당 전송을 겪은 각 요청에 기록한다. 분담 횟수는 batch 전체에서 한 번만 센다. 분담 복사 payload는 프레임 전체의 크기를 균등 배분한다. 논리 payload에서는 실제 feature 행의 소유 요청에 바이트를 배정한다. 두 값은 집계 기준이 다르다. Goodput은 선택한 요청의 첫 예정 도착부터 마지막 완료까지 계산했다. 최대 지속 QPS가 아니다.

Graph PV/D ON은 Native P/DV보다 측정한 payload가 22.7% 작았다. 방향 전달은 더 자주 했지만, Expanded 경계는 더 짧았다. Phase VIII actor의 결과와 다르다. 전체 요청 latency에서 ON과 OFF의 우열을 별도로 해석해야 한다.

### Expanded boundary 분해

각 셀은 요청당 ms와 해당 경계 대비 비율이다. 두 표는 각각 같은 시간을 분해한다. 두 표의 합을 더하지 않는다. 반올림으로 합계에 차이가 날 수 있다.

| 방향 | P/DV | PV/D ON | PV/D OFF |
|---|---:|---:|---:|
| Initial Target/Draft KV | 69.087 (100%) | — | — |
| Initial P→D feature | — | 0.368 (1.6%) | 0.387 (1.4%) |
| Repeated V→D | — | 16.228 (70.6%) | 18.675 (65.4%) |
| Repeated D→V | — | 6.403 (27.8%) | 6.509 (22.8%) |
| Additional embedding | — | 0.000 (0.0%) | 2.985 (10.5%) |
| Other exclusive work | — | <0.001 (<0.1%) | <0.001 (<0.1%) |
| Unclassified direction | 0.000 | 0.000 | 0.000 |
| **Total** | **69.087** | **22.999** | **28.555** |

| 비용 원인 또는 관측 위치 | P/DV | PV/D ON | PV/D OFF |
|---|---:|---:|---:|
| 경계 안의 GPU data movement | 9.948 (14.4%) | 2.234 (9.7%) | 2.255 (7.9%) |
| Packing / staging | UNMEASURED | 3.812 (16.6%) | 4.463 (15.6%) |
| 순수 transport startup | UNMEASURED | UNMEASURED | UNMEASURED |
| Host coordination | 13.664 (19.8%) | 0.000 배정 | 0.000 배정 |
| Synchronization만 식별한 시간 | UNMEASURED | UNMEASURED | UNMEASURED |
| Receiver readiness | 18.577 (26.9%) | UNMEASURED | UNMEASURED |
| Remote embedding computation | — | 0.000 | 2.541 (8.9%) |
| Unclassified cost | 26.897 (38.9%) | 16.953 (73.7%) | 19.296 (67.6%) |
| **Total** | **69.087** | **22.999** | **28.555** |

P/DV의 Exposed KV는 62.681 ms였다. Backend READ 서비스 평균은 33.890 ms였다. READ 서비스는 위 표의 대기와 겹칠 수 있다. 별도 비용으로 더하지 않는다. Host coordination은 실제 READ 호출 구간 중 복사와 겹치지 않은 부분이다. Receiver readiness는 완료 확인과 스케줄러 dispatch 사이의 구간이다. 0.000 ms를 배정한 칸은 해당 비용 자체가 없음을 뜻하지 않는다.

PV/D ON에서 평균 16.75 kB의 proposal이 돌아오는 D→V 경계는 6.403 ms였다. 반복 feature 90.819 MB를 전달한 V→D 경계는 16.228 ms였다. 두 경계의 차이는 두 payload의 차이만큼 크지 않았다. 데이터 크기만으로 경계가 결정되지 않는다는 관측이다. D→V의 6.403 ms 전부가 startup이나 synchronization이라는 뜻은 아니다.

Embedding OFF는 요청마다 평균 139.447개 bonus vector를 보냈다. 벡터 합계는 평균 1,142,353 B였다. 임베딩 때문에 추가한 transport 제출은 0회다. PV GPU는 이미 token ID를 알고 있었고, 기존 feature 메시지에 벡터를 넣었다. 전체 payload 차이는 1.056 MB였다. 두 실행의 실제 round 수가 38건 중 25건에서만 같았다. Vector만의 차이와 전체 차이는 동일하지 않다.

OFF−ON의 요청별 Expanded 경계 차이는 평균 **+5.556 ms [5.126, 5.977]**였다. TTFT 차이는 +2.401 ms [−0.574, 5.223], TPOT 차이는 +0.002 ms/token [−0.004, 0.009], E2E 차이는 +4.490 ms [−2.674, 12.229]였다. 괄호는 문서 단위 95% CI다. 별도 서버 시작과 경량 계측의 27건에서는 Expanded 시간이 68.928, 22.557, 25.977 ms였다. 이때 OFF−ON 차이도 +3.420 ms [2.833, 3.993]였다. 두 캡처는 embedding replication이 경계를 줄였다는 근거를 제공한다. Streaming latency 또는 goodput의 확실한 개선까지 입증하지는 않는다.

OFF는 Draft GPU의 BF16 embedding 파라미터 1,244,659,712 B를 제거했다. 별도 4,194,304 B query staging buffer를 사용했다. 두 관측값의 차이는 1,240,465,408 B다. 이는 파라미터와 지정 buffer의 계산상 차이다. Peak HBM의 같은 크기 감소를 뜻하지 않는다. Draft LM head의 storage는 바뀌지 않았다.

## 통신 모델과 별도 물리 계측

Advisor에게는 **T ≈ N × α + S / B**로 설명할 수 있다. 같은 transport에서 전송량 절감보다 반복 시작 비용이 더 크면, 작은 총 payload도 더 오래 걸릴 수 있다. 실제 두 경로는 transport가 서로 다르다. 아래 적합값은 각 transport의 격리 실험에서 얻었다. Expanded 경계에 맞추어 조정하지 않았다.

| 대표 조건 | P/DV | PV/D ON | PV/D OFF |
|---|---:|---:|---:|
| Payload S (MB/request) | 171.966 | 132.851 | 133.907 |
| 실제 transport 제출의 요청별 분담 N | 1.000 READ | 76.342 copies | 76.250 copies |
| α, P(V)→D(V) / D→PV (µs) | HOLD FIT | 16.209 / 12.499 | 16.209 / 12.499 |
| B, P(V)→D(V) / D→PV (GB/s) | HOLD FIT | 397.635 / 92.865 | 397.635 / 92.865 |
| 분담 모델의 startup / transmission (ms) | UNMEASURED | 1.096 / 0.333 | 1.094 / 0.336 |
| 분담 모델의 합 (ms) | UNMEASURED | 1.429 | 1.430 |
| 참여한 전체 패킷 모델의 startup / transmission (ms) | UNMEASURED | 4.007 / 1.296 | 4.003 / 1.306 |
| 참여한 전체 패킷 모델의 합 (ms) | UNMEASURED | 5.303 | 5.309 |
| 실측 Expanded boundary (ms) | 69.087 | 22.999 | 28.555 |

전체 패킷 모델은 batch 공유 패킷을 한 요청의 관점에서 계산한다. 모델과 실측 경계의 차이는 ON 17.696 ms, OFF 23.246 ms다. 이 차이는 단순 모델로 설명되지 않는 값이다. 별도 비용 원인으로 분류하지 않는다. 분담 모델은 여러 요청의 합계에서 공유 전송을 중복 계산하지 않는 서비스 비용이다. NIXL과 PV/D 사이의 startup 증가량은 추정할 수 없었다.

NIXL contiguous READ는 별도 적합을 얻었다. 하지만 실제 요청과 같은 64 KiB strided descriptor 계열에서 유효한 α와 B를 함께 얻지 못했다. Contiguous 적합을 실제 KV 요청에 사용하지 않았다. GPU 4–5에서 2,624개 descriptor와 171,966,464 B를 사용한 격리 READ의 backend 서비스 중앙값은 30.933 ms였다. 같은 쌍의 online READ 평균은 33.890 ms였다. 두 값은 실행 조건과 집계 방식이 다르다.

별도 GPU 2–3 Nsight 캡처에서도 Graph PV/D ON의 endpoint를 확인했다. P/V→D copy 1,568건과 D→P/V copy 1,568건을 프레임에 연결했다. P/V→D의 중앙 payload와 device activity 시간은 2,623,088 B와 8.288 µs였다. D→P/V는 480 B와 1.600 µs였다. 별도 CPU API 기록에서도 copy마다 stream-wait 제출 2회를 확인했다. 이 측정은 5% 기준을 통과했다. 그림 7–9에는 GPU 4–5의 기록만 사용했다.

GPU 0–1의 일반 모드에서 NVLink 하드웨어 payload 카운터도 읽었다. 공통 도착 구간 안의 송신율은 P/DV 0.214, ON 0.169, OFF 0.171 GB/s였다. 이는 GPU 쌍 단위다. Counter 기록 구간은 약 26.4–26.9초였다. 워밍업은 제외했다. 요청별 순수 DMA 시간이나 전체 on-wire protocol bytes로 해석하지 않았다.

일반 모드의 p95 TTFT는 125.466, 55.165, 55.351 ms였다. p95 TPOT는 1.565, 1.684, 1.634 ms/token이었다. p95 E2E는 1,724.626, 1,770.603, 1,721.065 ms였다. 세 경로 모두 streaming SLO를 40/40건 충족했다. 이 결과는 batch-invariant 정합성·계측 표와 분리한 짧은 성능 스크리닝이다. 다른 GPU 쌍에서의 정합성 또는 지속 처리 용량을 입증하지 않는다.

## 여섯 가지 변수와 최종 판정

- **입력 길이:** 1K–32K의 다섯 점을 수집했다. 128 token 고정 출력의 세 경로 비교는 모두 계측 관문을 통과하지 못했다. 그림 1에는 진단값만 표시했다. 별도로 적격인 32K/64, 0.34 req/s에서는 11건의 Expanded 경계가 P/DV 351.463 ms, ON 12.700 ms, OFF 14.210 ms였다.
- **출력 길이:** 적격인 128/256/512 token에서 ON은 각각 7.548/11.676/16.127 ms였다. OFF는 8.420/14.587/19.489 ms였다. P/DV는 77.712/76.179/74.185 ms로 같은 증가를 보이지 않았다. 64 token은 계측 기준 미달이다. 1,024 token은 위 대표 조건이다.
- **Offered QPS:** 8K/512에서 0.60과 0.80 req/s는 적격이었다. 요청당 경계는 P/DV 150.330→149.595 ms, ON 25.135→25.605 ms, OFF 29.374→29.658 ms였다. 각 점은 16건과 15건이다. 0.20 req/s는 정합성 관문을 통과하지 못했다. 이 세 점으로 단조 증가나 포화점을 판단하지 않는다.
- **Acceptance 및 round count:** ON에서 관측한 acceptance로 20–40% 14건과 40–60% 24건을 나눴다. Round bins는 80–119회 12건, 120–159회 19건, 160–199회 7건이다. 양쪽 분석은 같은 요청을 세 경로에서 비교했다. Acceptance와 round count는 조작하지 않았으므로 독립적인 인과 효과를 뜻하지 않는다.
- **Speculation length:** DFlash K7은 일치하는 CPU 배치로 다시 실행했을 때 ON의 AR 일치가 4/24건이었다. K15는 비교에 적격이었다. EAGLE3 K5와 K7은 P/DV와 ON 모두 32/32건이 일치했다. K3에서 ON은 5/32건이었다. EAGLE3 OFF는 `HOLD_RUNTIME`이다. 따라서 두 모델에서 ON/OFF 효과가 같다고 할 수 없다.

DFlash OFF의 별도 실요청 확인에서 embedding 입력은 64/64 batch, 1,024개 query row가 bitwise 일치했다. 이 중 한 batch는 실제 prefill을 포함했다. 확인을 위해 동기화했으므로 성능 측정에 사용하지 않았다. 전체 출력 정합성과 per-round proposal equality는 다르다. 후자는 별도로 입증하지 않았다.

**판정: `PARTIAL_MOTIVATION_EVIDENCE`.** 9개 그림과 세 경로의 적격 대표 계측을 확보했다. 일부 sweep, EAGLE3 OFF, 실제 blocking 시간과 원인별 startup·synchronization 분해는 아직 보류다. 반복 경계가 payload 크기만으로 설명되지 않는다는 Motivation은 유지된다. Graph PV/D가 항상 더 긴 경계를 가진다는 주장으로 확대할 수 없다.

## Phase VIII 결과를 다시 확인한 범위

DFlash K15, 1K/1024, 1.25 req/s의 적격 요청 45건을 원자료에서 다시 연결했다. P/DV가 보고한 KV payload는 요청당 171.966 MB였다. PV/D actor의 측정된 텐서 및 제어 payload는 132.380 MB였다. 공유 batch payload는 중복 계산하지 않았다. 양쪽 수치는 wire traffic이 아니다. Actor 경로의 요청별 방향 전달은 평균 275.867회였다. 이는 실제 요청·응답 메시지 기록을 두 방향으로 센 값이다. P/DV의 논리 handoff는 요청당 1회였다.

같은 Expanded 정의에서 P/DV는 69.631 ms, PV/D actor는 502.839 ms였다. 차이는 433.208 ms였다. 좁은 양방향 호스트 메시지는 63.731 ms였다. 직접 식별한 원격 전용 작업은 92.555 ms였다. 반복 V→D와 D→V 경계는 각각 294.156 ms와 197.738 ms였다. 이 값은 순수 전송 시간이 아니다.

기존 미분류 구간 410.284 ms는 Expanded DV 경계의 81.6%였다. 그 구간을 다음과 같이 다시 위치별로 분리했다. 같은 구간을 두 번 세지 않았다.

| 기존 미분류 구간과 겹친 관측 위치 | 평균 ms/request | Expanded DV 대비 |
|---|---:|---:|
| Draft actor queue | 13.211 | 2.6% |
| Actor 입력 준비 구간 | 222.345 | 44.2% |
| Actor 실행·출력 준비 구간 | 44.894 | 8.9% |
| 송신 측에서 관측한 대기 구간 | 11.500 | 2.3% |
| 위 위치에 배정되지 않은 구간 | 118.333 | 23.5% |
| 합계 | 410.284 | 81.6% |

**위치가 식별되지 않은 비중은 23.5%다. 원인이 식별되지 않은 기존 비중이 81.6%에서 23.5%로 줄었다는 뜻은 아니다.** 예를 들어 입력 준비 구간에는 실제 복사, 실행 준비, 호스트 처리와 대기가 함께 들어갈 수 있다. 이번 분석은 이 구간들의 시간적 위치를 확인했다. 각 원인의 독립적인 기여를 확인하지는 못했다.

반대 조건도 있다. Phase VIII의 DFlash K15, 32K/64, 0.34 req/s 적격 13건에서 Expanded KV는 393.588 ms, Expanded DV는 161.476 ms였다. 초기 KV가 더 컸다. 관측된 actor payload는 1,368.221 MB였다. Native의 KV payload는 5,502.927 MB였다. 이 결과의 서비스 부하는 SLO-ineligible screening 범위였다.

[Phase VI 보고서](sd_pdv_phase6_causal_motivation_and_dv_locality_summary.md) · [Phase VIII 보고서](sd_pdv_phase8_multifactor_dv_overhead_amplification_summary.md) · [Phase VIII 기존 종합 그림](../sd_pdv_phase8/artifacts/figures/19_motivation_composite.pdf) · [잔여 구간 위치 분석](../sd_pdv_unified_motivation/legacy_residual_location.csv)

## 측정 기준

Target은 Qwen3-8B다. H100 SXM 80 GB 두 장을 각 비교에 사용했다. 고정한 BF16, TP1, CUDA Graph, chunked prefill, APC OFF와 batch token budget 8192를 유지했다. 각 점은 같은 GPU 쌍, 동일한 prompt hash, 요청 순서와 예정 도착으로 비교했다. 서로 다른 점은 다른 GPU 쌍에서 실행될 수 있다. 모든 쌍의 GPU 연결은 NV18이었다.

그림 7–9는 같은 profile 요청 집합을 사용한다. 일반 serving과 batch-invariant profile은 별도 표다. 완료하지 않았거나 캡처 구간 밖에 있는 요청은 물리 비교에서 제외했다. 그 수와 원인은 qualification receipt에 남겼다. 막대의 신뢰구간은 문서 단위 bootstrap 95% CI다.

5% Clean/Profile/Clean 관문을 적용했다. TTFT p95, TPOT p95, E2E p95와 token throughput을 검사했다. 요청별 시간의 합은 client 기록을 기준으로 검사했다. 합계 오차 기준은 중앙값 2%, p95 5%다. 이 관문을 통과했다고 모든 비용 원인을 식별한 것은 아니다.

Embedding ON은 이전 PoC에서 이미 local lookup을 사용했다. 두 모델의 3,148개 제안 호출에서 embedding vector 전송이 0 B, 0회였다. 그 PoC의 전체 출력 정합성은 모델별 13/16건으로 HOLD였다. 이번에는 ON과 OFF의 전체 token ID를 서로 비교했다. 같은 TP1 Target AR과도 별도로 비교했다.

OFF에서는 Draft GPU가 embedding 행렬을 유지하지 않는다. DFlash의 가변 bonus token은 PV GPU에서 조회한다. 요청마다 필요한 8,192 B 벡터 한 개를 기존 feature 메시지에 넣는다. 나머지 K개의 mask token은 같은 상수 embedding을 쓰므로 매번 전송하지 않는다. 초기 loader 과정의 복사는 요청 중 전송에 포함하지 않는다. Draft LM head는 그대로 유지했다. EAGLE3의 새 autoregressive token은 이전 단계의 진행 결과에 의존한다. 같은 coalescing 방식을 EAGLE3 OFF에 적용하지 않았다.

[Phase XIII 보고서](sd_pdv_phase13_structural_alpha_discovery_summary.md) · [Embedding PoC, 5207102c34](https://github.com/jyssys/MLLM-EP/blob/5207102c34330a7e319b3b94b3bbbd450a520a7d/poc_flashvep/reports/pvd_embedding_replication_poc_summary.md) · [비용 정의](../sd_pdv_unified_motivation/cost_definition.md)

## 산출물

[Advisor 그림 인덱스](../sd_pdv_unified_motivation/figures/index.html) · [6변수 종합 그림](../sd_pdv_unified_motivation/figures/10_six_factor_motivation_composite.pdf) · [아키텍처 종합 그림](../sd_pdv_unified_motivation/figures/11_architecture_comparison_composite.pdf) · [개념 실행 그림](../sd_pdv_unified_motivation/figures/12_conceptual_communication_timeline.pdf) · [실측 실행 그림](../sd_pdv_unified_motivation/figures/13_measured_gpu_timeline.pdf)

계측 시작은 14:59:37 KST였다. 마지막 GPU 복원 확인은 16:39:59 KST였다. 98건의 예약을 기록했다. 예약은 10.137 GPU-hours였고, 복원 시간을 제외한 실험 프로세스 점유는 9.945 GPU-hours였다. 두 값은 SM kernel-active 시간과 다르다.

승인된 burner를 반환한 GPU에 복원했다. 종료 확인 구간에 GPU 0, 1, 2, 3, 6, 7은 각각 131,072개의 새 토큰을 생성했다. GPU 4와 5는 각각 32,768개를 생성했다. 기존 checkout, TTS-PDV `a80c1bba119`, resume 파일과 중지 프로세스 상태를 변경하지 않았다. [GPU 예약](../sd_pdv_unified_motivation/gpu_reservations.csv) · [복원 확인서](../sd_pdv_unified_motivation/burner_final.json) · [보존 확인서](../sd_pdv_unified_motivation/preservation.json)

원자료: `/home/esjung/external/sd-pdv-unified-motivation-20261215-raw.tar.zst`. 실행 명령과 revision, prompt bank, request 로그, 계측 원본을 포함한다. SHA-256: `52d5fa3f199f9b389ff6acda5bd03b262420ccb0f6916fe5c53c8cec4bd16de3`. Git에는 그림, 집계표, 계측 코드와 타임라인 발췌만 포함한다. [산출물 목록 및 checksum](../sd_pdv_unified_motivation/artifact_manifest.json)
