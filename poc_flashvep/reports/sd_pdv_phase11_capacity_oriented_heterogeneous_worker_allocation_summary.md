# SD-PDV Phase XI — 용량 중심 이종 K P/DV 워커 배치

Native P/DV에서 워커별 고정 K와 요청별 DV 라우팅을 구현했다. DFlash와 EAGLE3에서 이종 K와 Greedy 정합성을 검증했다. 주요 DFlash 지속 대조에서는 HSWA가 강한 aggregate 라우팅 H8보다 적격 처리 용량을 높이지 못했다.

5GPU LongBench에서 동종 P/DV의 최대 적격 실측값은 QPS 12였다. H8과 HSWA는 QPS 10이었다. QPS 12의 HSWA는 TPOT를 줄였지만 TTFT가 커져 SLO를 통과하지 못했다. 높은 Prefill 대기열은 DV 선택 전에 관측됐다.

같은 GPU 예산의 TP 대조에서는 workload에 따라 결과가 달랐다. 5GPU LongBench에서 동종 P/DV와 HSWA는 PV/D+TP4보다 높은 streaming goodput을 두 독립 시작에서 기록했다. 2GPU의 짧은 입력 대조에서는 Agg TP2의 TTFT와 TPOT가 둘 다 낮았다. 아키텍처의 이득을 SD-aware 라우팅의 추가 이득으로 해석하지 않는다.

| Track | 판정 | 범위 |
|---|---|---|
| A — D/V 비용 | 조건부 근거. 고부하 공동 계측은 HOLD | QPS 1–3의 공동 관측과 더 높은 부하의 독립 구성요소 계측을 구분한다. QPS 1–6의 단조 증가는 입증하지 못했다. |
| B — HSWA | `NO_INCREMENTAL_SD_ROUTING_BENEFIT` | 이종 K 실행과 정합성은 확인했다. H8을 넘는 지속 capacity 이득은 확보하지 못했다. |
| C — 강한 기준선 | `GO_STRONG_BASELINE_EVALUATION`의 Native TP 범위 | 같은 GPU 예산의 실제 QPS 대조를 확보했다. 공식 prior work에 대한 직접 순위는 HOLD다. |

## 평가 범위

P/DV를 기본 구조로 고정했다. DV 워커마다 하나의 speculation length K를 설정했다. 실행 중에는 워커의 역할이나 K를 변경하지 않는다. 새 요청만 다른 DV 워커로 보낼 수 있다.

[Phase X](sd_pdv_phase10_speculation_aware_worker_allocation_summary.md)의 고정 배분 대조 46개 중 33개에서 Agg의 TTFT가 낮고 P/DV의 TPOT가 낮았다. 해당 [TTFT–TPOT 그림](../sd_pdv_phase10/results/figures/06_tradeoff_scatter.pdf)은 재사용 자료다. 이 관측은 TPOT가 중요한 서비스의 연구 범위를 정하는 근거다. 모든 서비스에서 P/DV가 우수하다는 뜻은 아니다.

두 질문을 구분한다. 첫째, 같은 GPU 예산에서 이종 K 구성이 최선의 동종 K보다 나은가? 둘째, 같은 이종 후보군에서 HSWA의 요청별 진행량과 streaming tail 정보가 aggregate 라우팅보다 나은가? 둘 중 하나만 성립하면 해당 범위만 보고한다.

정합성 로그, 물리 비용, clean serving 측정, 모델 추정, 실측 후보의 offline oracle은 별도 증거다. 이전 Phase의 관측치는 재사용한 자료로 표시한다.

## 실행 및 평가 계약

공통 플랫폼은 Qwen3-8B BF16, DFlash K7/K15 또는 EAGLE3 K3/K5/K7을 사용한다. vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1이다. CUDA Graph와 Chunked Prefill을 켠다. APC는 끈다. 워커의 global token budget은 8,192로 고정한다.

주 기준은 TTFT 2초, TPOT 10ms/token, 요청별 양의 burst-gap p95 100ms다. 사전 등록한 혼합 workload의 TTFT 한도는 5초다. E2E 한도는 5초 + 허용 출력 토큰 수 × 33ms다. 정상 완료가 필요하다. Joint SLO attainment가 90% 이상이어야 한다. 기존 SLO인 TTFT 5초, TPOT 33ms/token, burst-gap p95 150ms는 별도로 계산한다.

지속 capacity에는 180초 이상의 도착 구간을 사용한다. 중간 20–85% 구간에서 실제 완료율이 같은 구간의 요청 도착률의 93% 이상이어야 한다. 허용 backlog 증가율은 0.10 requests/s와 해당 도착률의 5% 중 큰 값이다. 짧은 실행은 capacity 판정에 넣지 않는다. 실측 부하 사이를 보간하지 않는다.

정합성은 batch-invariant Greedy의 전체 토큰열로 판단한다. 같은 TP의 Target AR을 독립적으로 두 번 시작한다. 두 기준이 일치해야 SD 결과를 승격한다. Greedy 검증은 확률적 sampling의 동일성을 입증하지 않는다.

신뢰구간은 원문 단위로 계산했다. 같은 원문의 반복 요청을 함께 재표집했다. 신뢰구간은 한 시작 안의 변동을 나타낸다. 별도 서버 시작 간 변동과 구분한다.

## 구현

각 DV 워커에 별도 Native speculation 설정을 전달한다. Prefill 워커가 Native NIXL KV descriptor를 반환하면 라우터가 DV 워커를 선택한다. KV descriptor, KV ownership, Target checkpoint 및 토큰 방출 경로는 수정하지 않는다.

H8과 H9는 K별 과거 서비스 수요와 현재 queue를 사용한다. H9는 요청군별 round 진행량, 노출된 round 간격 및 streaming tail 위험을 추가로 본다. 이 round 간격은 물리 GPU 시간이 아니다. 피드백 대조는 완료된 이전 요청의 TPOT와 진행량만 사용한다. 평가 요청의 미래 acceptance 및 출력 길이는 사용하지 않는다.

Natural EOS 요청은 하나의 기본 요청군을 사용한다. H9는 과거 domain별 자료가 있으면 그 자료로 진행량과 tail을 추정한다. 전체 요청의 미래 acceptance를 직접 예측하거나 부하 중 K를 바꾸지 않는다. 주 곡선은 피드백을 끈 H9를 사용한다. 피드백은 별도 대조다.

실제 고정 배치는 정합성을 통과한 후보를 개발 serving 실측으로 비교해 선택했다. H8과 H9에는 같은 후보군과 학습 자료를 제공했다. 과거 용량 추정은 라우팅과 별도 오프라인 배치 대조에 사용했다. 주 곡선은 과거 용량 추정만으로 선택한 배치의 성능을 입증하지 않는다.

공통 학습 입력은 History A 40개, B 794개, C 198개 코호트다. History별 40코호트 대조에서 B의 DFlash K7과 C의 EAGLE3 K7 자료가 없었다. 따라서 샘플 수가 같다는 사실만으로 후보 K의 학습 기회도 같다고 해석하지 않는다. Capacity prior는 과거 토큰 처리율에서 계산한 추정값이다. 실측 지속 capacity와 구분한다.

21개 개발 조건의 오프라인 대조에서 관측 최선과 일치한 선택은 A가 10건, B가 5건, C가 11건이었다. 전체 결합 History는 5건이었다. History를 각각 40코호트로 제한하면 A, B, C는 각각 10건, 11건, 8건이었다. 각 출처의 기댓값으로 배치를 실제 시험 전에 고른 성능 비교는 아니다. 이전 H0–H5의 재실행은 개발 실측 후보를 대상으로 한 오프라인 대조다.

기본 곡선은 같은 구성을 여러 QPS에서 유지하는 Protocol A다. 개발 자료와 동결된 시험 입력은 분리했다. 새 입력에는 시험 문서 372개가 있다. 개발 문서는 288개다. 과거 자료 및 개발 자료와의 시험 문서 ID와 prompt hash 교집합은 각각 0이었다.

Protocol B의 부하별 선택도 별도로 동결했다. 그러나 예약 시간 제한으로 새 serving은 시작하지 못했다. 그 선택을 실측 결과나 Protocol A 곡선의 점으로 표시하지 않는다.

3GPU 독립 반복을 확보하기 위해 대기 중이던 외부 재현 예약을 반복 뒤로 옮겼다. 이미 실행 중인 대조는 중단하지 않았다. 이전 예약은 GPU를 할당받기 전에 종료했다. 새 예약의 실행 명령, 입력, GPU 집합 및 마감은 바꾸지 않았다.

남은 시간에는 EAGLE3의 전체 부하 곡선보다 세 정책의 짝지은 대조를 우선했다. EAGLE3의 held-out 실행 전에 기존 지속 격자 [4, 8, 12]의 중간점인 QPS 8만 남겼다. 이 변경은 부하점을 줄였다. 후보, 입력, 모델, GPU 예산 및 SLO는 바꾸지 않았다. 단일 지점은 serving capacity를 확정하지 않는다.

설계, 원자료 위치, SLO와 판정 규칙은 [구현 문서](../sd_pdv_phase11/README.md)와 [평가 계약](../sd_pdv_phase11/EVALUATION.md)에 있다.

5GPU의 동결 계획은 13개 서빙 구성이다. 동종 기준선은 세 workload 모두 3P/2DV, K15다. H8과 HSWA는 workload마다 같은 배치를 골랐다. LongBench는 2P/3DV [7, 15, 15], 혼합 입력은 2P/3DV [7, 15, 7], 8K/256은 3P/2DV [7, 15]다. 일반 queue-aware 대조도 같은 워커와 K를 쓴다. LongBench에는 5GPU PV TP4 + Draft TP1 K15도 포함한다. 이 계획은 시험 결과를 보기 전에 동결했다.

## 실제 이종 K 실행과 정합성

5GPU의 2P/3DV에서 DFlash의 DV K 벡터 [7, 15, 7]과 EAGLE3의 [3, 5, 7]을 각각 실행했다. Prefill은 각각 K15와 K5였다. 새 개발 문서의 두 독립 Target AR 시작은 LongBench, 8K/256, 혼합 입력에서 각각 24/24건, 합계 72/72건이 일치했다. 두 이종 실행도 각 AR 기준과 72/72건이 일치했다.

각 workload에서 여섯 P→DV 경로를 모두 사용했다. 시작 인자와 실제 speculation 카운터의 K가 일치했다. 알고리즘별 LongBench 24건 중 17건이 EOS로 정상 완료했다. 두 알고리즘은 각각 72/72건에서 draft rejection을 보고했다. 전체 출력 일치는 검증한 Greedy 범위에서만 성립한다. 장치 내부의 모든 상태 전이를 직접 관측한 것은 아니다.

초기 별도 문서 은행에서는 첫 Agg AR과 반복 Agg AR이 64건 중 4건에서 달랐다. 불일치의 원인은 확정하지 못했다. 해당 실행은 진단으로 보존했다. 같은 은행의 독립 P/DV AR 두 시작은 64/64건이 일치했다. 위의 새 문서 은행에서는 두 AR을 모두 요구했다.

DFlash 취소 대조에서 LongBench와 혼합 입력은 DV 경로마다 한 건씩, 총 세 건을 각각 중단했다. 두 조건에서 중단 전 prefix와 재실행 출력이 AR과 일치했다. 각 조건의 정상 동시 요청 21건도 완료했다. 초기 8K/256 대조에서는 한 요청의 Prefill HTTP 연결이 DV 배정 전에 종료됐다. 그 요청의 재실행은 정확했지만 초기 취소 대조 전체를 통과한 것으로 집계하지 않았다.

새 HTTP 연결을 사용한 5GPU 재검증은 세 workload에서 각각 3/3건의 취소와 같은 DV 경로의 재실행을 완료했다. 재실행을 포함한 72/72건의 비교 출력이 Target AR과 일치했다. 8K/256의 연결 종료는 재발하지 않았다. 이전 종료 원인을 확정한 것은 아니다.

5GPU의 초기 정합성 표에서 30개 구성·워크로드 대조를 마쳤다. 각 대조는 두 독립 AR 기준에 대해 24/24건이 일치했다. 그중 이종 K 대조 12개는 취소·재실행도 통과했다. 여기에는 DFlash의 두 2P/3DV K 벡터, 한 3P/2DV K 벡터, EAGLE3의 2P/3DV K 벡터가 포함된다. 이 수는 서로 다른 30개 문서 집합의 결과가 아니다.

3GPU의 DFlash 1P/2DV, DV K 벡터 [7, 15]에서도 같은 세 workload가 Target AR과 72/72건 일치했다. 취소 대조에서는 각 workload의 두 DV 경로에서 한 건씩 중단했다. 6건 모두 같은 DV로 재실행했고 AR과 일치했다. 나머지 동시 요청은 66/66건 정상 완료했다.

## TP 기준선의 정합성

새 개발 은행에서 두 독립 TP4 Target AR 시작이 96/96건에 대해 전체 토큰열 일치를 보였다. LongBench, 8K/256, 혼합 입력 및 1K/512가 각각 24건이다.

5GPU의 PV TP4 + Draft TP1은 DFlash K7과 K15 모두에서 두 AR 기준 각각 96/96건과 일치했다. CUDA Graph를 사용했다. 이 새 문서 은행에서 통과한 결과다. Phase X의 이전 문서 은행에서 관측한 AR 불일치의 원인이 해결됐다는 증거는 아니다. 5GPU의 정식 성능 대조에 앞서 두 K를 별도 개발 실행에서 비교한다.

4GPU 순수 Agg TP4도 같은 은행의 두 기준과 일치했다. DFlash K7, DFlash K15, EAGLE3 K5가 각각 96/96건을 통과했다. 이 정합성 결과는 G4 Serving 성능과 별개다.

4GPU 성능 대조에서는 동종 P/DV, H8 및 HSWA의 배분을 모두 2P/2DV로 고정했다. 동종 워커는 DV K15였다. H8과 HSWA는 [7, 15]였다. Agg TP4는 개발 대조에서 K7과 K15를 비교한 뒤 K15로 고정했다. 세 지속 부하는 QPS 4·8·12다. QPS 14는 단기 대조다.

Phase X의 옛 입력을 사용한 두 새 TP4 AR 시작은 LongBench와 1K/512에서 각각 48/48건이 일치했다. 각 새 시작과 이전 두 번째 시작의 대조에서는 각각 47/48건과 48/48건만 일치했다. 새 반복성 결과는 이전 AR 불일치의 원인을 확정하지 않는다.

5GPU PV/D+TP4의 QPS 4 개발 실행은 두 K 모두 64/64건을 정상 완료했다. 엄격한 SLO는 K7이 57/64건, K15가 60/64건 충족했다. K15의 중앙 구간 완료 처리율은 3.878 requests/s였다. 같은 구간의 도착률 4.265 requests/s의 93%에 못 미쳤다. 두 실행은 모두 약 16초의 도착 구간이다. 이 값으로 지속 capacity를 판정하지 않는다.

## QPS별 D/V 비용

주 비용은 P/DV의 초기 노출 KV handoff와 PV/D의 반복 Non-compute D/V boundary다. 정상 Draft와 Verification GPU 연산은 boundary에서 제외한다. Boundary에는 원인을 분리하지 못한 호스트 및 스케줄링 시간도 남는다. 전체 값을 원격 전용 통신 비용으로 해석하지 않는다.

| 부하 | 짝지은 요청 | KV 평균 (ms) | D/V 경계 평균 (ms) | 평균의 비율 [95% CI] | 범위 |
|---:|---:|---:|---:|---:|---|
| QPS 1 | 21 | 108.238 | 310.824 | 2.872× [1.795, 4.148] | 적격. 15건에서 같은 batch shape 경계 포함 |
| QPS 2 | 6 | 123.844 | 366.682 | 2.961× [0.826, 8.320] | 적격. 같은 batch shape 경계 포함 |
| QPS 3 | 7 | 111.593 | 63.548 | 0.569× [0.170, 1.386] | 적격. Batch shape 대조 없음 |

QPS 2와 3 표본의 회당 경계 비용은 각각 4.900ms와 4.783ms였다. 표본의 평균 관측 사이클 수는 각각 74.83과 13.29였다. 누적 경계 차이는 주로 관측 사이클 수 항에 대응한다. 캡처 창의 요청 구성이 다르다. QPS의 인과 효과는 이 대조만으로 구분할 수 없다.

QPS 2와 3의 비율 신뢰구간에는 1이 포함된다. 두 점의 평균만으로 비용이 역전된 부하 경계를 확정하지 않는다.

QPS 1 적격 실행은 호스트 이벤트를 관측 창 뒤에 직렬화했다. PV/D의 관측 TPOT p95 변화는 +4.33%였다. 이전 QPS 1 시도는 다른 요청 수와 관측 창을 사용했다. 새 방식만의 효과는 이 대조에서 분리하지 못했다.

QPS 3 관측 창에서 전용 Draft GPU의 kernel-active 비율은 21.22%였다. 두 Target GPU의 평균은 68.65%였다. 이 값은 전체 QPS 구간의 활용률이 아니다. 다른 prior work의 전용 GPU로 외삽하지 않는다.

Phase X의 적격 QPS 1.6과 3.2 참조도 별도로 표시한다. KV와 D/V 평균은 각각 117.207ms와 289.457ms, 111.642ms와 204.649ms였다. 이 점들은 이번 실행의 관측으로 집계하지 않는다.

첫 짧은 캡처의 QPS 4–6은 관측 관문을 통과하지 못했다. QPS 4에서 P/DV의 Clean 간 TPOT p95 차이는 5.82%였다. QPS 5에서는 P/DV의 Clean 간 TPOT p95 차이가 6.13%였다. PV/D의 관측 E2E p95는 6.32% 증가했다. QPS 6에서는 P/DV의 Clean 간 TTFT p95 차이가 5.66%였다. PV/D의 관측 TPOT p95는 8.52% 증가했다. 이 시도의 결과는 진단으로 보존했다.

지연 기록 방식의 QPS 4.8에서 P/DV의 관측 TPOT p95는 두 Clean 평균보다 5.95% 높았다. PV/D는 serving 변동 기준을 통과했다. 그러나 GPU 관측 창이 계획의 97.25%만 덮었다. 98% 기록 기준을 통과하지 못했다.

QPS 4.8의 시작 RPC는 계획 시각보다 약 1.0–1.6ms 뒤에 전송됐다. 모든 GPU의 공통 기록은 220.4ms 뒤에 시작됐다. 이 차이는 관측 창 커버리지를 줄였다. 지연이 어느 내부 단계에서 생겼는지는 확정하지 않았다.

QPS 6.4의 지연 기록 단기 실행에서는 각 arm의 세 코호트가 모두 256/256건을 완료했다. 이전 CUDA/NIXL 중단은 이 실행에서 재발하지 않았다. P/DV의 Clean 간 TTFT p95 차이는 8.12%였다. P/DV의 관측 TTFT p95는 두 Clean 평균보다 17.94% 낮았다. PV/D의 관측 TTFT p95는 5.40% 높았다. 이 실행은 적격 high-load 물리 결과가 아니다.

QPS 4에서 P/DV의 호스트 전용 KV 계측은 176/176건이 정합성과 관측 관문을 통과했다. 평균은 109.087ms [95% CI 101.489, 117.424]였다. 관측 변동의 가장 큰 절대값은 TPOT p95 1.00%였다. Clean 간 변동의 가장 큰 값은 E2E p95 2.16%였다.

QPS 4.8에서도 호스트 전용 KV 계측이 224/224건에서 통과했다. 평균은 110.684ms [95% CI 103.541, 117.879]였다. 관측 변동의 최대 절대값은 TTFT p95 1.59%였다. Clean 간 최대 변동은 TPOT p95 2.96%였다. 이 결과는 QPS 4.8의 GPU 기반 D/V 계측을 승격하지 않는다.

별도 PV/D 물리 실행에서는 QPS 4의 D/V 경계 평균이 259.808ms [95% CI 154.654, 382.165; 12건]였다. 이 실행은 PV/D 구성요소의 관문을 통과했다. 호스트 KV의 176건과 동일한 관측 표본이 아니다. 이 두 수치로 짝지은 비율, 추가 원격 비용 또는 전체 지연의 인과 분해를 계산하지 않는다.

같은 QPS 4 PV/D의 6.888초 관측 창에서 Draft GPU의 kernel-active 비율은 17.89%였다. 두 Target GPU는 76.11%와 69.73%였다. 이는 이 캡처의 실행 불균형을 보여준다. 모든 QPS나 TP 기반 prior work의 활용률을 뜻하지 않는다.

QPS 4.8의 재시도에서는 계획한 15초 중 14.773초를 공통 기록했다. 98% 창 커버리지 관문을 통과했다. 224/224건의 출력이 Target AR과 일치했다. 그러나 관측 실행의 TTFT p95가 두 Clean 실행 평균보다 6.62% 높았다. 관측 관문을 통과하지 못했다. 완전한 물리 lifecycle 52건의 평균 D/V 경계 294.423ms는 진단으로만 보존했다. 주 곡선이나 증가율 계산에 넣지 않았다.

## 개발 실행에서 확인한 배분과 라우팅 효과

아래 대조는 5GPU, DFlash, LongBench, QPS 12에서 같은 64건의 요청을 사용했다. Prefill과 DV 모두 K15였다. 이 실험으로 지속 capacity를 판정하지 않는다.

| 배분 | TTFT p95 (ms) | TPOT p95 (ms/token) | 엄격한 SLO 통과 | 관측 Prefill 대기열 최대 |
|---|---:|---:|---:|---:|
| 1P/4DV | 3,964.539 | 5.095 | 15/64 | 15건 |
| 2P/3DV | 997.125 | 5.550 | 64/64 | 0건 |
| 3P/2DV | 731.978 | 6.231 | 64/64 | 0건 |

1P/4DV의 DV 대기열은 관측 최대 1건이었다. DV K만 7로 바꾼 대조에서도 엄격한 SLO는 15/64건이었다. Prefill 대기열의 관측 최대도 15건이었다. 이 조건에서는 DV의 수나 K만으로 초기 지연 문제를 해결하지 못했다.

5GPU의 2P/3DV 혼합 K 배치 [7, 15, 7]에서 HSWA는 LongBench QPS 6·9·12의 K 배정을 aggregate 기준선과 각각 22/64, 32/64, 22/64건에서 다르게 했다. 양쪽은 각 조건에서 64/64건이 엄격한 SLO를 충족했다. HSWA의 라우팅 결정 p95는 세 조건에서 약 115–125µs였다. 이 시간은 HTTP 호출이나 KV 전달 시간이 아니다.

같은 혼합 배치의 혼합 요청 QPS 3.2에서 HSWA goodput은 2.346 requests/s였다. Aggregate 기준선은 2.164 requests/s였다. 동종 2P/3DV K15는 2.377 requests/s였다. 세 실행은 모두 엄격한 SLO를 64/64건 충족했다. 따라서 HSWA와 aggregate의 goodput 차이는 이 표본에서 더 많은 요청이 SLO를 맞춘 결과가 아니다.

일반 serving에서 두 혼합 정책의 전체 출력이 32/64건에서 일치했다. 이 일치 표본에서 HSWA − aggregate의 TPOT 평균 차이는 +0.034ms/token이었다. 문서 단위 95% CI는 [−0.061, +0.127]ms/token이었다. 이 대조는 batch-invariant Greedy 정합성 검증과 별개다.

5GPU 혼합 입력 QPS 3.2에서 Prefill K15와 2P/3DV를 고정했다. DV만 K15에서 K7로 바꿨다. 네 요청군 모두에서 K7의 짝지은 평균 TPOT가 높았다. 차이는 균형 요청 +0.545ms/token [95% CI +0.399, +0.679; 16건], 4K 요청 +0.339 [+0.190, +0.455; 17건], 긴 출력 요청 +0.436 [+0.097, +0.873; 16건], 긴 입력 요청 +0.696 [+0.580, +0.819; 15건]이었다. 전체 출력이 일치한 부분집합에서도 차이의 방향은 같았다. 이는 64건의 개발 대조다. 모든 부하와 알고리즘에서 K15가 낫다는 뜻은 아니다.

3GPU LongBench QPS 4·6·8에서 [7, 15] 벡터의 HSWA와 H8은 모두 64/64건의 엄격한 SLO를 충족했다. HSWA는 각각 24, 21, 30건의 K 배정을 바꿨다. HSWA의 TPOT p95는 H8보다 각각 3.68%, 4.29%, 5.11% 높았다.

3GPU 8K/256 QPS 2.2에서 H8의 한 요청이 Prefill HTTP 연결 종료로 실패했다. 실패는 DV 선택 전에 발생했다. HSWA와 일반 queue-aware는 모두 64/64건을 완료했다. 이 단기 결과를 HSWA의 capacity 개선으로 집계하지 않는다.

동일 입력과 도착 기록의 7개 개발 조건에서 각 계열의 실측 최선만 비교했다. 이종 K − 동종 K의 상대 goodput 차이는 3GPU에서 −0.84%~+0.58%, 5GPU에서 −1.32%~+0.87%였다. 이는 실행한 후보만 선택한 개발 oracle이다. 실제 held-out 선택의 이득도 아니고, 이종 K의 모든 후보에 대한 상한도 아니다.

5GPU EAGLE3 개발 대조에서도 서로 다른 DV K를 실제 실행했다. LongBench QPS 10의 2P/3DV에서 동종 DV K3·K5·K7과 이종 [3, 5, 7]의 H8·HSWA는 각각 64/64건을 통과했다. TPOT p95는 동종 K3가 5.587ms/token, H8이 6.119ms/token, HSWA가 5.924ms/token이었다. 이 대조는 짧은 64건의 실행이다.

같은 5GPU EAGLE3의 혼합 QPS 3.2에서 HSWA의 E2E p95는 4,073.775ms였다. H8의 5,353.883ms보다 낮았다. 동종 DV K3의 E2E p95는 4,119.637ms였다. 세 정책 모두 64/64건을 통과했다. 이 단기 차이만으로 지속 capacity 또는 알고리즘 일반화를 판단하지 않는다.

5GPU DFlash LongBench의 단기 QPS 12에서 배치 2P/3DV [7, 15, 7]을 유지했다. 다음 대조는 모두 64/64건의 SLO를 충족했다. Goodput 차이는 요청이 더 많이 통과한 차이가 아니다.

| 정책 | Goodput (requests/s) | TPOT p95 (ms/token) | HSWA와 다른 K 배정 (건) |
|---|---:|---:|---:|
| HSWA | 6.880 | 5.793 | — |
| H8 | 6.726 | 6.002 | 22 |
| H7 | 6.675 | 6.019 | 27 |
| Round robin | 6.569 | 5.817 | 30 |
| Random | 6.525 | 6.404 | 30 |
| 요청 domain별 과거 추정 제거 | 6.879 | 6.065 | 20 |
| Round progress 항 제거 | 6.769 | 6.170 | 20 |
| Streaming tail 항 제거 | 6.797 | 6.002 | 23 |
| 피드백 적용 | 6.946 | 6.094 | 21 |

Domain별 과거 추정을 제거하는 대조는 acceptance만 독립적으로 바꾼 것이 아니다. 위 항목들은 배정을 변경했다. 단기 실행 시간과 tail이 달라졌지만, 어느 항목의 지속 SLO 이득도 이 대조만으로 입증하지 않는다.

부하 구성이 시간에 따라 바뀌는 개발 trace에서 피드백 정책은 7번 보정했다. 같은 160건의 기준선과 비교해 25건의 K 배정이 달랐다. H8과 피드백 정책은 각각 160/160건을 통과했다. Goodput은 2.734와 2.732 requests/s였다. 이 대조에는 같은 trace의 피드백 없는 H9가 없다. 피드백만의 효과를 분리하지 않는다.

## 지속 serving 측정

등록한 평가 부하점 220개 중 214개를 실행했다. 지속 부하는 138점이고 단기 부하는 76점이다. 별도 개발 부하점 304개는 held-out 순위에서 제외했다. 이 수는 서로 다른 원문이나 독립 서버 시작의 수가 아니다.

5GPU의 첫 고정 배치 스윕은 지속 부하 43점과 단기 부하 30점을 기록했다. 두 증거 등급을 섞어 capacity를 계산하지 않는다.

### 5GPU LongBench

5GPU LongBench 동종 K 기준선의 첫 독립 시작은 지속 QPS 2·4·10에서 적격이었다. QPS 10에서 1,947/1,988건을 통과했고 Goodput은 9.749 requests/s였다. QPS 14와 16은 각각 2,466/2,775건과 2,331/3,192건을 통과했다. 정상 완료 및 backlog 조건은 충족했다. 두 부하는 90% SLO 조건을 충족하지 못했다.

QPS 14에서 TPOT 위반은 263건, burst-gap 위반은 90건, TTFT 위반은 1건이었다. 같은 요청에서 여러 제약을 위반할 수 있다. 이 경우에는 처리 실패가 아니라 streaming 지연이 적격 부하를 제한했다. QPS 12는 짧게 측정했다. 지속 capacity를 보간하지 않는다.

두 번째 시작에서는 기존 단기 격자점 QPS 12를 지속 측정했다. 동종 기준선은 2,285/2,385건을 통과했다. Goodput은 11.439 requests/s였고, 안정성 조건을 충족했다. QPS 14에서는 2,469/2,784건을 통과했다. 두 번째 QPS 14도 안정적이었으나 SLO 부적격이었다. QPS 12는 같은 배치를 유지한 한 번의 지속 측정이다.

QPS 12의 HSWA는 2,385/2,385건을 완료했고 대기열 증가 조건을 충족했다. SLO는 1,704건만 통과했다. Goodput은 8.483 requests/s로 동종 기준선보다 25.84% 낮았다. 짝지은 차이의 95% CI는 [−3.173, −2.700] requests/s였다. TPOT p95는 6.991ms/token으로 낮았지만, TTFT p95는 3,728.133ms로 증가했다.

같은 QPS 12에서 HSWA의 Prefill HTTP 응답 구간은 평균 1,441.535ms였다. 동종 기준선은 284.327ms였다. 관측한 Prefill 대기열 최대는 각각 38건과 2건이었다. DV 대기열 최대는 각각 3건과 4건이었다. 이 관측은 두 고정 배치의 차이다. K만의 효과 또는 Prefill GPU 연산 시간의 차이로 해석하지 않는다.

같은 QPS 12의 H8도 2,385/2,385건을 완료했다. SLO는 1,701건만 통과했다. TTFT p95는 3,736.220ms였고 Prefill 대기열 최대는 38건이었다. 같은 이종 배치를 사용한 두 정책이 모두 이 부하에서 부적격이었다.

5GPU LongBench의 시험 격자에서 최대 적격 지속 부하는 동종 P/DV가 QPS 12, H8과 HSWA가 QPS 10이었다. QPS 12의 이종 P/DV는 안정적인 완료와 별개로 TTFT 제약을 통과하지 못했다. 이 차이는 실측한 부하점의 차이다. 참 포화점을 보간한 값이 아니다.

같은 QPS 14에서 H8은 2,775/2,775건을 완료했다. 엄격한 SLO는 160건만 충족했다. TPOT p95는 6.912ms/token이었다. TPOT가 낮아도 이 조건의 전체 SLO는 충족하지 못했다.

이 H8 실행의 Prefill HTTP 응답 구간은 평균 13.182초였다. Prefill 응답부터 첫 토큰까지는 평균 163.043ms였다. 각각 2,775건의 기록이 있다. 관측한 Prefill 대기열은 최대 308건이었다. DV 대기열은 최대 3건이었다. 중앙 구간에서 도착률 14.165 requests/s와 완료율 12.446 requests/s가 관측됐다. Backlog 증가율 1.685 requests/s는 허용 한도 0.708 requests/s보다 높았다. 지연은 DV 배정 전 구간에 집중됐다. 이 구간은 Prefill GPU 연산 시간만을 의미하지 않는다.

두 이종 정책의 고정 LongBench 배치는 QPS 6의 적격 개발 대조를 근거로 선택됐다. 이 QPS에서 통과한 상대 지연 관문은 고정 배치가 더 높은 부하에서도 적격임을 보장하지 않는다. 높은 부하의 결과를 본 뒤 이 배치를 변경하지 않았다.

5GPU LongBench QPS 2에서 H8과 HSWA는 각각 384/384건을 통과했다. Goodput은 각각 1.93272와 1.93251 requests/s였다. HSWA는 190/384건의 K 배정을 바꿨다. K7의 배정은 H8의 65건과 HSWA의 151건이었다. 라우팅 결정 시간 p95는 H8 88.34µs, HSWA 122.61µs였다.

두 정책의 전체 출력이 일치한 요청은 253/384건이었다. 이 부분집합의 짝지은 평균 TPOT 차이(HSWA − H8)에 대한 문서 단위 95% CI는 [−0.032, +0.071]ms/token이었다. 이 낮은 부하에서는 배정 차이가 추가 SLO 충족으로 이어지지 않았다.

QPS 10에서 HSWA와 H8의 SLO 충족 수는 각각 1,972/1,988과 1,974/1,988건이었다. Goodput은 각각 9.867과 9.879 requests/s였다. 짝지은 goodput 차이의 95% CI는 [−0.043, +0.013] requests/s였다. HSWA는 804건의 K 배정을 바꿨다. HSWA의 TPOT p95는 동종 기준선보다 낮았지만(6.717 대 8.189ms/token), TTFT p95는 높았다(1,365.373 대 807.966ms). 5% TTFT 보호 기준을 충족하지 못했다.

같은 배치의 일반 queue-aware 기준선 H7은 QPS 10에서 1,973/1,988건을 통과했다. Goodput은 9.884 requests/s, TPOT p95는 6.385ms/token이었다. HSWA − H7의 짝지은 goodput 차이의 95% CI는 [−0.048, +0.008] requests/s였다. 같은 전체 출력의 1,250건으로 제한한 짝지은 평균 TPOT 차이는 HSWA에서 +0.093ms/token [95% CI +0.033, +0.171]이었다. 이 차이는 한 독립 시작의 선택된 부분집합에 해당한다.

QPS 14에서 HSWA의 엄격한 SLO 충족은 159/2,775건이었다. H8은 160/2,775건이었다. HSWA의 평균 Prefill HTTP 응답 구간은 13.380초였다. 관측한 최대 대기열은 Prefill 314건, DV 3건이었다. HSWA의 TPOT p95는 6.922ms/token이었다. HSWA와 H8의 K 배정은 1,153건에서 달랐다. DV 선택은 달라졌지만 두 실행의 병목은 같은 구간에 나타났다. 이는 첫 독립 시작의 결과다.

H7도 QPS 14에서 2,775건을 정상 완료했으나 SLO는 161건만 충족했다. 관측한 최대 대기열은 Prefill 307건, DV 3건이었다. 이 일반 라우팅 대조에서도 Prefill HTTP 응답 구간은 평균 13.193초였다.

독립 시작의 QPS 14에서 HSWA와 H8도 모두 2,784건을 완료했다. SLO를 충족한 요청은 각각 179건과 174건이었다. Prefill 대기열 최대는 각각 317건과 309건이었다. DV 대기열 최대는 두 실행 모두 3건이었다. 두 번째 시작에서도 대기열이 지속적으로 증가했다.

5GPU PV/D+TP4 K15의 첫 지속 실행은 LongBench QPS 2에서 369/384건, QPS 4에서 728/788건을 통과했다. 두 부하는 모두 안정성 관문도 통과했다. QPS 2에서 PV/D+TP4의 TTFT p95는 236.403ms로 HSWA의 583.429ms보다 낮았다. TPOT p95는 8.273ms/token으로 HSWA의 4.952ms/token보다 높았다.

QPS 10에서는 PV/D+TP4가 1,988/1,988건을 완료했다. 엄격한 SLO는 100건만 충족했다. Goodput은 0.484 requests/s였다. TTFT p95는 6,960.065ms, TPOT p95는 28.151ms/token, E2E p95는 12,431.447ms였다. 동종 P/DV도 같은 부하에서 PV/D+TP4보다 더 높은 goodput을 기록했다. 따라서 이 차이는 이종 K 또는 HSWA 라우팅만의 효과가 아니다.

독립 서버 시작과 새 도착 기록을 사용한 PV/D+TP4 QPS 10 대조도 1,985/1,985건을 완료했다. 엄격한 SLO를 충족한 요청은 54건이었다. Goodput은 0.261 requests/s였다. TPOT p95는 29.179ms/token이었다. 이 두 번째 시작도 안정적이었으나 SLO 부적격이었다.

같은 두 번째 QPS 10 대조에서 동종 P/DV와 HSWA는 각각 1,954/1,985건과 1,961/1,985건을 통과했다. Goodput은 9.817와 9.831 requests/s였다. HSWA의 TPOT p95는 동종 기준선보다 낮았다(6.527 대 7.887ms/token). TTFT p95는 높았다(1,506.423 대 805.616ms). 5% TTFT 보호 조건을 충족하지 못했다. PV/D+TP4에 대한 동종 P/DV 우위는 독립 시작에서도 재현됐다.

같은 두 번째 QPS 10의 H8은 1,956/1,985건을 통과했다. Goodput은 9.811 requests/s였다. HSWA − H8의 짝지은 goodput 차이의 95% CI는 [−0.010, +0.055] requests/s였다. HSWA는 818건의 K 배정을 바꿨다. 첫 시작과 두 번째 시작 모두에서 HSWA가 H8보다 낫다는 근거는 확보하지 못했다.

### 3GPU LongBench

3GPU LongBench 동종 기준선의 첫 독립 시작은 지속 QPS 1과 2에서 각각 197/197건과 384/384건을 통과했다. QPS 3–5는 짧은 대조였다. QPS 6은 1,189/1,189건을 완료했다. 안정성은 통과했지만 엄격한 SLO는 698건만 충족했다. TTFT 위반은 491건, TPOT 위반은 4건이었다. 두 집계는 서로 겹칠 수 있다. 이 실행의 TTFT p95는 3,103.637ms였다. TPOT p95는 6.024ms/token이었다.

같은 동종 기준선에서 QPS 8과 10은 각각 1,602/1,602건과 1,988/1,988건을 완료했다. 대기열 증가율은 각각 1.782와 3.862 requests/s였다. 두 부하는 안정성 관문을 통과하지 못했다. 모두 완료하는 것과 도착 부하를 지속해서 감당하는 것은 다르다.

같은 QPS 6의 H8과 HSWA는 각각 705/1,189건과 703/1,189건이 엄격한 SLO를 충족했다. 두 실행은 정상 완료와 안정성 조건을 통과했다. TTFT p95는 각각 3,070.151ms와 3,036.848ms였다. 두 실행 모두 Prefill 대기열의 관측 최대는 19건이었다. 시험한 1P/2DV에서는 이종 K 라우팅으로 2초 TTFT 제약을 충족하지 못했다.

같은 QPS 6의 일반 queue-aware H7은 730/1,189건을 통과했다. 이 실행도 정상 완료와 안정성 조건은 충족했지만, 90% SLO 조건은 충족하지 못했다.

독립 시작의 QPS 2에서 동종 P/DV, H8 및 HSWA는 각각 429/429건을 통과했다. QPS 6에서는 같은 순서로 643/1,179건, 646/1,179건, 631/1,179건을 통과했다. 동종과 H8은 각각 한 건의 Prefill HTTP 연결 종료를 기록했다. HSWA는 1,179건을 모두 완료했다. 세 실행 모두 엄격한 SLO에 부적격이었다. HSWA의 TTFT p95는 6,713.186ms였다. 낮은 TPOT p95인 5.992ms/token만으로는 joint SLO를 충족하지 못했다.

3GPU PV/D+TP2 K15의 LongBench QPS 2에서는 348/384건이 엄격한 SLO를 통과했다. 이 실행은 90%와 안정성 조건을 모두 충족했다. Goodput은 1.745 requests/s였다. 같은 부하의 HSWA는 383/384건과 1.927 requests/s였다. PV/D+TP2의 TTFT p95는 더 낮았고(350.631 대 769.685ms), TPOT p95는 더 높았다(13.471 대 5.188ms/token). 낮은 부하에서도 두 지연의 우위가 항상 일치하지 않았다.

PV/D+TP2의 두 번째 QPS 2는 429건을 모두 완료했지만 369건만 SLO를 충족했다. 대기열 안정성은 통과했다. 새 도착 기록에서는 90%를 통과하지 못했다. 첫 시작의 QPS 2 적격성을 두 번 재현한 것은 아니다.

3GPU LongBench QPS 6의 PV/D+TP2는 1,189/1,189건을 완료했다. 엄격한 SLO는 154건만 충족했다. TTFT p95는 858.019ms였다. TPOT p95는 40.232ms/token이었다. P/DV 세 구성의 goodput은 더 높았다. 이 세 구성도 90%에는 못 미쳤다. 따라서 이 점에서 엄격한 지속 capacity를 달성했다고 해석하지 않는다.

3GPU PV/D+TP2의 QPS 8·10에서는 각각 8/1,602건과 3/1,988건이 SLO를 충족했다. 모든 요청은 완료됐다. 두 부하에서 PV/D+TP2의 완료 토큰 처리율은 HSWA보다 높았다. 두 실행은 모두 안정성 관문을 통과하지 못했다. 처리 토큰 수의 우위는 streaming 서비스의 적격 capacity 우위가 아니었다.

### 4GPU LongBench

QPS 4에서 동종 P/DV와 Agg TP4는 각각 786/788건과 772/788건이 엄격한 SLO를 충족했다. 두 실행은 정상 완료 및 대기열 안정성 조건을 통과했다. Agg TP4의 TTFT p95는 230.947ms였다. 동종 P/DV의 TTFT p95는 658.499ms였다.

QPS 8에서 두 구성은 모두 1,602건을 완료했다. 동종 P/DV는 1,586건을, Agg TP4는 1,423건을 통과했다. Goodput은 각각 7.958과 7.167 requests/s였다. Agg TP4는 안정적이었지만 90%에 못 미쳤다. Agg TP4의 TTFT p95는 더 낮았다(362.087 대 1,000.111ms). TPOT p95는 더 높았다(14.638 대 7.150ms/token).

지속 QPS 12에서는 동종 P/DV와 Agg TP4가 모두 2,402건을 완료했다. SLO는 각각 1,785건과 214건을 충족했다. 두 실행은 안정적이었으나 SLO 부적격이었다. QPS 14의 단기 결과로 이 부하에서의 지속 capacity를 추정하지 않는다.

H8과 HSWA의 QPS 8 SLO 충족은 각각 1,588/1,602건과 1,585/1,602건이었다. 두 실행은 적격이었다. QPS 12에서는 각각 1,689/2,402건과 1,754/2,402건을 통과했다. 안정적이었지만 두 실행 모두 부적격이었다. 세 P/DV 정책의 최대 적격 실측점은 QPS 8이었다. Agg TP4는 QPS 4였다. 각 부하는 한 번의 지속 측정이다.

QPS 8의 HSWA는 Agg TP4보다 goodput이 10.92% 높고 TPOT p95가 49.88% 낮았다. TTFT p95는 168.80% 높았고 E2E p95는 7.09% 높았다. 모든 지연에서 우위를 보인 것은 아니다. 같은 P/DV 배치의 H8과 비교한 goodput 차이의 95% CI는 [−0.051, +0.039] requests/s였다. HSWA가 808/1,602건의 K 배정을 바꿨지만, 그 차이로 추가 capacity를 얻지 못했다.

### 2GPU 짧은 입력 대조

1K/512 대조에서는 순수 Agg TP2와 Native 1P/1DV를 비교했다. 두 구성의 K를 개발 자료에서 따로 선택했다. Agg TP2는 K7, Native 1P/1DV는 K15였다. 이 대조는 배포의 비교다. 고정 K에서 TP만 바꾼 대조가 아니다.

지속 QPS 3에서 두 구성은 모두 598/598건을 통과했다. Agg TP2의 TTFT p95는 48.092ms, TPOT p95는 2.596ms/token이었다. Native 1P/1DV의 값은 각각 164.535ms와 3.438ms/token이었다. 짧은 입력에서는 순수 Agg TP가 두 지연에서 모두 유리했다.

지속 QPS 6에서도 두 구성은 모두 1,189/1,189건을 통과했다. Agg TP2의 TTFT p95는 56.210ms, TPOT p95는 2.835ms/token이었다. Native 1P/1DV는 각각 177.511ms와 4.103ms/token이었다. P/DV가 항상 더 낮은 TPOT를 제공한다는 결론은 이 대조와 맞지 않는다.

지속 QPS 7에서도 두 구성은 모두 1,380/1,380건을 통과했다. Agg TP2의 TTFT p95는 58.478ms, TPOT p95는 2.931ms/token이었다. Native 1P/1DV는 각각 181.800ms와 4.338ms/token이었다. 두 구성의 가장 높은 적격 실측 부하는 QPS 7이다. 그 위의 부하는 실측하지 않았다.

### 혼합 및 8K/256

5GPU 혼합 workload의 지속 QPS 3.2에서는 동종 기준선, H8, HSWA가 모두 635/635건을 통과했다. QPS 5에서는 각각 979/985, 985/985, 985/985건을 통과했다. 세 구성 모두 안정적이었다. 첫 QPS 5의 goodput은 각각 4.909, 4.932, 4.936 requests/s였다.

QPS 5에서 HSWA는 동종 기준선보다 TPOT p95가 16.41% 낮았다. TTFT p95는 33.13% 높았다. TTFT 보호 기준을 통과하지 못했다. H8과 HSWA는 387/985건에서 서로 다른 K를 선택했다. 두 정책이 모든 요청의 SLO를 충족했으므로 0.004 requests/s의 goodput 차이는 전체 실행 시간의 차이다. 전체 출력이 일치한 528건의 짝지은 평균 TPOT 차이(HSWA − H8)는 −0.042ms/token [95% CI −0.085, +0.001]이었다.

혼합 QPS 5의 일반 queue-aware H7도 같은 이종 배치로 985/985건을 통과했다. Goodput은 4.932 requests/s였다. 이 지점의 높은 attainment는 HSWA의 요청별 추정이 있어야만 얻을 수 있는 결과가 아니었다.

5GPU 혼합 QPS 5의 두 번째 시작에서 동종 기준선은 981/989건을 통과했다. H8과 HSWA는 각각 989/989건을 통과했다. Goodput은 각각 4.905, 4.947, 4.955 requests/s였다. 두 이종 정책의 TPOT p95는 모두 약 6.636ms/token이었다. HSWA의 TTFT p95는 1,496.777ms로 동종 기준선의 1,047.851ms보다 높았다. 두 번째 시작도 5% TTFT 보호 조건을 통과하지 못했다.

3GPU 혼합 QPS 2.4의 첫 H7, H8, HSWA 실행은 각각 465/466건을 정상 완료했다. 세 실행에서 요청 한 건씩의 Prefill HTTP 연결이 응답 전에 종료됐다. H7과 H8의 실패 요청 ID는 같았다. HSWA의 ID는 달랐다. 어느 실패 요청도 DV 워커를 선택하지 않았다. 세 실행의 대기열 증가율은 모두 0.003 requests/s 이하였다. 정상 완료 관문을 통과하지 못했다. 포화나 라우팅 정책의 결함으로 단정하지 않는다.

3GPU 혼합 QPS 3.6에서 동종 기준선은 723/724건을, H8과 HSWA는 각각 724/724건을 통과했다. 세 구성은 안정적이었다. HSWA의 TPOT p95는 6.313ms/token이었다. 동종 기준선의 7.300ms/token보다 13.52% 낮았다. TTFT p95는 1.48% 높았다. 이 대조는 지연과 처리율 보호 조건을 통과했다.

같은 QPS 3.6의 H8도 TPOT p95 6.334ms/token을 기록했다. HSWA는 H8과 비교해 274/724건에서 K 배정을 바꿨다. 전체 출력이 일치한 399건의 평균 TPOT 차이(HSWA − H8)는 +0.017ms/token [95% CI −0.032, +0.065]이었다. 첫 시작의 이종 배치 효과와 추가 라우팅 효과를 구분한다.

같은 QPS 3.6의 PV/D+TP2는 724/724건을 완료했지만, SLO는 189건만 충족했다. Goodput은 0.934 requests/s였다. HSWA의 3.596 requests/s보다 낮았다. PV/D+TP2의 TTFT p95는 더 낮았지만(955.374 대 2,363.739ms), TPOT p95는 더 높았다(28.317 대 6.313ms/token).

새 도착 기록에서 혼합 QPS 3.6을 반복했다. 동종 기준선과 HSWA는 각각 656/736건과 657/736건이 SLO를 충족했다. HSWA는 한 건을 정상 완료하지 못했다. HSWA의 TPOT p95는 다시 낮았다(6.338 대 7.087ms/token). 그러나 두 정책의 TTFT p95는 각각 6,073ms와 6,002ms였다. 둘 다 90%에 못 미쳤다. 첫 시작의 적격성은 반복에서 재현되지 않았다.

같은 반복에서 H8은 656/736건을 통과했다. TPOT p95는 6.364ms/token이었다. PV/D+TP2는 모든 요청을 완료했으나 173/736건만 통과했다. 두 이종 P/DV 정책의 TPOT는 다시 낮았지만, 이 시작에서 어느 정책도 같은 부하의 엄격한 SLO를 달성하지 못했다.

5GPU의 고정 8K/256, QPS 4.4에서는 동종 기준선, H8, HSWA가 각각 869/870, 868/870, 870/870건을 통과했다. 세 구성 모두 3P/2DV였다. 세 실행은 안정적이었다. Goodput은 각각 4.357, 4.349, 4.350 requests/s였다. HSWA의 TPOT p95는 7.896ms/token이었다. 동종 기준선은 7.706ms/token이었다. 이 부하에서 이종 K로 바꾼 효과는 작았다.

3GPU 8K/256의 QPS 3.2에서는 동종 기준선, H8, HSWA가 각각 606/635, 626/635, 628/635건을 통과했다. 세 실행은 안정적이었다. HSWA의 TPOT p95는 동종 기준선보다 26.46% 낮았다. TTFT p95는 657.279ms에서 1,627.399ms로 증가했다. 이 대조는 Prefill과 DV 워커 수가 모두 바뀌는 대조다.

같은 QPS 3.2에서 HSWA는 H8보다 goodput이 0.35% 높고 TPOT p95가 2.40% 낮았다. 같은 전체 출력의 392건에서 짝지은 평균 TPOT 차이는 −0.038ms/token [95% CI −0.059, −0.014]이었다. 이 작은 차이는 한 시작의 결과다. 두 정책의 적격 실측 부하가 달라지지는 않았다.

3GPU 8K/256 QPS 3.2에서 PV/D+TP2는 635/635건을 완료했지만 159건만 SLO를 충족했다. TPOT p95는 22.401ms/token이었다. 같은 부하의 HSWA는 628/635건과 TPOT p95 6.971ms/token을 기록했다. 두 실행의 완료 토큰 처리율은 약 814 tokens/s였다. PV/D+TP2의 TTFT p95는 더 낮았다(611.375 대 1,627.399ms).

### 5GPU에서 확인한 지속 capacity

| Workload | 구성 | 최대 적격 실측 QPS | 다음 부적격 지속 QPS | 최대 적격 goodput (requests/s) | 최대 부하의 독립 시작 |
|---|---|---:|---:|---:|---:|
| LongBench | 동종 P/DV | 12 | 14 | 11.439 | 1 |
| LongBench | H7 | 10 | 14 | 9.884 | 1 |
| LongBench | H8 | 10 | 12 | 9.845 | 2 |
| LongBench | HSWA | 10 | 12 | 9.849 | 2 |
| LongBench | PV/D+TP4 | 4 | 10 | 3.659 | 1 |
| 혼합 | 동종 P/DV | 5 | 미측정 | 4.907 | 2 |
| 혼합 | H8 | 5 | 미측정 | 4.939 | 2 |
| 혼합 | HSWA | 5 | 미측정 | 4.945 | 2 |
| 8K/256 | 동종 P/DV | 4.4 | 미측정 | 4.357 | 1 |
| 8K/256 | H8 | 4.4 | 미측정 | 4.349 | 1 |
| 8K/256 | HSWA | 4.4 | 미측정 | 4.350 | 1 |

복수 시작이 있는 부하에서 모두 적격이어야 표에 포함했다. 해당 부하의 goodput은 시작 간 중앙값이다. 다음 부적격 지속점이 없으면 최대 적격값은 하한이다. 표의 최대치는 보간한 처리 한계가 아니다.

### EAGLE3의 별도 held-out 대조

5GPU LongBench QPS 8에서 세 정책 모두 2P/3DV였다. 동종 기준선의 DV는 모두 K3이었다. H8과 HSWA는 [3, 5, 7]이었다. 세 구성은 모두 1,602건을 완료했다. SLO 충족 수는 동종 기준선 1,602건, H8 1,601건, HSWA 1,598건이었다. 모두 적격이었다.

Goodput은 각각 8.000, 7.978, 7.973 requests/s였다. TPOT p95는 각각 6.272, 6.693, 6.719ms/token이었다. HSWA는 H8과 비교해 1,042/1,602건의 K 배정을 바꿨다. 짝지은 goodput 차이의 95% CI는 [−0.030, +0.015] requests/s였다. 이 알고리즘의 단일 지속점에서도 추가 이득을 확인하지 못했다. 최대 capacity를 측정한 것은 아니다.

### 2–4GPU의 최대 적격 실측 QPS

| DFlash workload | GPU | 동종 P/DV | H8 | HSWA | TP 대조 |
|---|---:|---:|---:|---:|---|
| 짧은 입력 1K/512 | 2 | 7 | 해당 없음 | 해당 없음 | Agg TP2: 7 |
| LongBench | 3 | 2 | 2 | 2 | PV/D+TP2: 1 |
| 혼합 | 3 | 2.4 | 1.4 | 1.4 | PV/D+TP2: 적격 지속점 없음 |
| 8K/256 | 3 | 3.2 | 3.2 | 3.2 | PV/D+TP2: 1.2 |
| LongBench | 4 | 8 | 8 | 8 | Agg TP4: 4 |

3GPU 혼합 QPS 2.4에서 H8과 HSWA는 Prefill HTTP 연결 종료 한 건씩으로 정상 완료 관문을 통과하지 못했다. QPS 3.6에서는 새 도착 기록의 반복이 부적격이었다. 이 표를 부하가 증가할수록 성능이 항상 악화된다는 증거로 해석하지 않는다.

### H8과 HSWA의 종합 대조

짝지은 지속 대조 33개에서 두 정책이 모두 적격인 점은 21개였다. 이 21개에서 HSWA의 goodput 상대 차이 중앙값은 −0.011%였다. TPOT p95는 중앙값 기준 0.382% 높았다. 어느 점도 goodput이 10% 증가하지 않았다.

HSWA만 적격인 한 점은 3GPU 8K/256 QPS 1.2였다. H8의 229건 중 한 건은 Prefill 응답 전에 연결이 종료됐다. DV 배정은 없었다. 이 예외를 SD-aware 라우팅이 만든 capacity 이득으로 해석하지 않는다.

## 공식 prior work와 공통 플랫폼의 구분

공식 재현은 원래 모델, Runtime 및 실행 경로의 확인이다. 직접 성능 대조에는 같은 GPU 예산, 모델, 출력 계약, 도착 기록 및 정합성이 필요하다. 외부 구현의 오류나 미실행을 HSWA의 성능 승리로 집계하지 않는다. 공식 소스, 고정 revision 및 라이선스는 [소스 감사](../sd_pdv_phase11/UPSTREAM.md)에 있다.

[Phase X](sd_pdv_phase10_speculation_aware_worker_allocation_summary.md)에서 MineDraft의 TP2 Target과 별도 Draft 경로를 실행했다. TETRIS는 제한된 진단 실행에서 확인했다. 공식 Graph 경로와 전체 출력 정합성은 그 단계에서 확인하지 못했다. StarSD는 두 Target에서 총 128건을 처리했지만 Target AR과의 전체 출력 일치 관문은 통과하지 못했다. 같은 Drafter에 연결됐다는 사실은 여러 Target의 요청을 한 Draft forward로 합쳤다는 증거가 아니다.

Phase X의 SwiftSpec은 AWQ 변환과 Draft Graph 캡처 뒤 추론에서 종료됐다. 공식 단일 요청 결과를 얻더라도 이 보고서의 지속 SLO-goodput과 직접 비교하지 않는다. SPECTRE의 Phase X 실행은 Main 94/96건과 Secondary 39/39건을 완료했다. 정합성은 확보하지 못했다. Secondary 서비스와 관련 GPU를 제외한 순위는 작성하지 않는다. 이 숫자는 Phase XI 측정으로 집계하지 않는다.

Phase XI의 MineDraft TP2 + Draft 대조는 TETRIS를 켠 상태에서 CUDA Graph 캡처까지 완료했다. Graph 대조는 225초 제한에 걸렸다. 요청 출력 결과를 남기지 못했다. 별도 eager 실행은 QPS 1.35에서 32/32건을 완료했다. 이 실행의 독립 Target AR 대조는 예약 시간 제한으로 시작하지 못했다. 따라서 eager 결과는 정합성이 입증된 성능 기준선이 아니다.

Phase XI의 StarSD는 3GPU에서 96/96건을 완료했다. 같은 Target AR과 전체 출력이 일치한 요청은 88/96건이었다. 공식 실행 참고 자료로 남겼다. SwiftSpec의 동기 진단에서는 분산 추론 프로세스가 SIGSEGV로 종료됐다. 단일 요청 지연도 순위에 넣지 않는다. SPECTRE의 새 실행은 예약 시간이 부족해 실행하지 않았다.

## 연구 질문별 답변

### Motivation

1. **KV handoff.** 공동 적격 QPS 1·2·3의 평균은 108.238·123.844·111.593ms였다. 별도 호스트 계측에서 QPS 4와 4.8은 각각 109.087ms와 110.684ms였다. QPS 5·6에도 같은 적격 점이 있는 것으로 채우지 않는다.
2. **D/V boundary.** 공동 적격 QPS 1·2·3의 평균은 310.824·366.682·63.548ms였다. 표본별 반복 횟수가 달랐다. 이것은 부하에 따른 단조 증가의 증거가 아니다.
3. **고부하 계측.** 이전 QPS 6.4의 CUDA/NIXL 중단은 단기 재실행에서 나타나지 않았다. 5% 관문은 통과하지 못했다. QPS 4.8의 호스트 KV 계측은 별도로 통과했다. 런타임 중단의 부재와 물리 계측 적격성을 구분한다.
4. **고부하 증가.** QPS 4의 PV/D 구성요소는 259.808ms였다. 이 값은 독립 표본이다. QPS 3과의 차이로 원격 비용 증가를 확정하지 않는다.
5. **Draft GPU.** 적격 관측 창의 Draft GPU kernel-active 비율은 QPS 3에서 21.22%, QPS 4에서 17.89%였다. 같은 창의 두 Target보다 낮았다. TP 기반 또는 공식 prior work 전체에 일반화하지 않는다.

### Worker allocation과 routing

6. **이종 K 실행.** 같은 P 워커에서 서로 다른 K의 DV 워커로 Native NIXL KV를 보냈다. 검증한 DFlash와 EAGLE3 구성에서 Greedy, EOS 및 취소 후 재실행을 확인했다. 실행 중 K 변경이나 요청 이전은 하지 않았다.
7. **동종 대비.** 3GPU 혼합의 한 지속점에서는 같은 부하의 동종 기준선보다 TPOT가 낮았다. 5GPU LongBench의 최대 적격 실측 부하는 오히려 동종 기준선이 더 높았다. 하나의 전역 결론으로 합치지 않는다.
8. **요청군별 K.** 5GPU 개발 혼합의 고정 배분 대조에서는 네 요청군 모두 DV K15에서 평균 TPOT가 낮았다. 그 대조에서 요청군 간 최적 K의 역전은 관측하지 못했다. 라우팅 그림은 실제 배정 비율을 표시한다. 요청군별 최적 K의 인과 추정이 아니다.
9. **워커 배분.** 5GPU LongBench에서 3P/2DV 동종 배치는 QPS 12에서 적격이었다. 2P/3DV 이종 배치는 같은 부하에서 TTFT로 부적격이었다. 5GPU 8K/256에서는 세 정책 모두 3P/2DV를 선택했다. 시험한 후보 밖의 최적 배분을 추정하지 않는다.
10. **History.** History는 K별 라우팅 추정에 쓰였다. 주 곡선의 워커 배분은 별도 개발 실측으로 고정했다. History만 바꾼 오프라인 대조와 온라인 성능을 구분한다.
11. **일반 queue-aware.** H7은 같은 5GPU 혼합 QPS 5에서 985/985건을 충족했다. 5GPU LongBench QPS 10에서 H7은 1,973/1,988건을 충족했다. 시험한 지점에서 HSWA가 일반 queue-aware보다 일관되게 낫지 않았다.
12. **Aggregate H8.** 5GPU LongBench의 두 시작에서 실제 K 배정은 수백 건 달랐다. Goodput 및 지연의 재현 가능한 추가 이득은 확보하지 못했다. 3GPU 8K/256의 QPS 3.2에서 관측한 작은 차이는 단일 시작의 결과다.
13. **Feedback.** 부하 구성이 변하는 160건의 개발 trace에서 보정값을 7번 바꿨다. H8과 피드백 정책 모두 SLO를 160/160건 충족했다. 이 진단에서 별도 이득은 확인하지 못했다. 주 곡선은 피드백을 끈 고정 정책이다.
14. **Pool fragmentation.** 요청군별 배정 및 DV 활동을 기록했다. 그것으로 분할에 따른 독립적인 성능 손실을 계산하지 않았다. 5GPU LongBench 고부하에서 확인한 큰 지연은 DV 배정 전 구간에 집중됐다.

### 실제 serving 성능

15. **최대 적격 실측 부하.** DFlash LongBench의 HSWA가 통과한 최대 실측 부하는 3GPU QPS 2, 4GPU QPS 8, 5GPU QPS 10이었다. 격자 사이의 처리 한계는 측정하지 않았다.
16. **동종 대비 capacity.** 5GPU에서는 HSWA QPS 10과 동종 P/DV QPS 12였다. 실측점 기준 HSWA가 16.7% 낮았다. 4GPU에서는 두 정책 모두 QPS 8이었다.
17. **Agg TP 대비.** 4GPU LongBench QPS 8에서 HSWA의 goodput은 Agg TP4보다 10.92% 높았다. TPOT p95는 49.88% 낮았다. TTFT 및 E2E 보호 기준은 충족하지 못했다. 특히 짧은 2GPU 입력에서는 Agg TP2가 TTFT와 TPOT 모두에서 더 낮았다.
18. **PV/D TP 대비.** 5GPU LongBench QPS 10의 두 시작에서 HSWA의 goodput은 9.867·9.831 requests/s였다. 같은 시작별 PV/D+TP4 값은 0.484·0.261 requests/s였다. HSWA의 TPOT p95는 두 시작에서 각각 76.14%와 77.63% 낮았다. 동종 P/DV도 같은 PV/D+TP4보다 좋았다.
19. **큰 차이가 난 부하.** TP 비교에서는 5GPU LongBench QPS 10이 큰 차이를 보인 대표점이다. 같은 부하에서도 H8과 HSWA는 비슷했다. TP 배치에 대한 우위를 SD-aware 라우팅의 추가 이득으로 집계하지 않는다.
20. **기준선이 유리한 범위.** 2GPU 1K/512에서 Agg TP2의 두 지연이 더 낮았다. 5GPU LongBench QPS 12에서는 동종 P/DV가 적격이고 HSWA가 부적격이었다. 낮은 부하에서도 TP 배치의 TTFT 우위가 관측됐다.
21. **지속 재현.** 5GPU LongBench QPS 10에서 PV/D+TP4 대비 P/DV의 결과는 두 독립 시작에서 재현됐다. 같은 비교에서 HSWA에만 해당하는 추가 이득은 재현되지 않았다.

### 공식 prior work

22. **MineDraft.** TETRIS를 켠 공식 Runtime의 eager 경로로 32건을 완료했다. Graph 경로는 출력 전 시간 제한에 걸렸다. 독립 AR 정합성이나 batch-parallel overlap 실측은 확보하지 못했다.
23. **StarSD.** Shared Drafter의 3GPU 실행은 96건을 처리했다. 전체 출력 일치는 88/96건이었다. 정합성 적격 serving 비교나 merged Draft batching의 증거는 아니다.
24. **SwiftSpec.** 진단 실행은 SIGSEGV로 종료됐다. 정합성이 확인된 TP 추론 및 온라인 성능은 미측정이다.
25. **SPECTRE.** Phase XI의 Main과 Secondary serving은 실행하지 않았다. 두 서비스 및 전체 GPU를 합산하는 계약은 다음 대조에도 필요하다.
26. **직접 비교 가능 범위.** 정합성을 통과한 공통 플랫폼의 Agg TP2·TP4와 PV/D TP2·TP4를 비교했다. Group A 네 연구 중 같은 모델 및 서비스 계약으로 직접 순위를 매길 수 있는 결과는 없었다.
27. **성능 순위.** 목표 LongBench의 일부 부하에서 HSWA의 SLO-goodput은 적격 Native TP 기준선보다 높았다. 동종 P/DV도 강했다. 공식 prior work보다 성능이 좋다고 주장하지 않는다.

### 연구 판단

28. **SD-specific 기여.** 서로 다른 K의 Native DV 워커와 요청별 배정은 실제로 구현됐다. K 배정은 달라졌다. 이 실행 변경이 H8을 이기는 지속 goodput이나 capacity 이득으로 이어진다는 근거는 확보하지 못했다.
29. **핵심 Method로서의 근거.** 현재 자료로는 HSWA를 논문의 핵심 성능 Method로 주장하기 어렵다. 같은 GPU 예산과 사전 등록 SLO에서 P/DV와 TP의 적용 범위를 비교한 자료는 남는다. TP를 이긴 사례만으로 HSWA의 독립적인 기여를 주장하지 않는다.
30. **남은 병목.** 시험한 몇 배치에서는 DV보다 Prefill 응답 구간이 먼저 병목이 됐다. 배치 계획에 해당 구간의 부하별 tail을 반영할 필요가 있다. 고부하 물리 계측과 Prefill HTTP 연결 종료의 원인도 남아 있다.

## GPU 예산과 보존

H100 SXM 80GB 8개에서 예약 시간은 73.367 GPU-hours였다. 실제 실험 시간은 73.247 GPU-hours였다. 최초와 최종 실험 사이의 실측 구간은 9.578시간이었다. 39개 예약 요청은 모두 종료 상태에 도달했다. 실제 할당을 시작한 예약은 33개였다. 겹친 예약이나 등록 명령 변경은 없었다.

등록 track의 실제 실험 시간은 A 5.265, B 17.562, C 50.419 GPU-hours였다. 고부하 공동 계측의 반복 시도보다 지속 대조와 정합성이 확인된 TP 비교에 더 많은 시간을 사용했다. 미실행 및 취소한 예약은 성능 결과에 넣지 않았다. History만 바꾼 추가 온라인 진단은 GPU 할당 전에 취소했다.

기존 8개 checkout의 HEAD와 Git index는 시작 때와 같았다. TTS-PDV의 `a80c1bba119` 저장 상태와 `resume_batch.json`을 보존했다. 보류된 세 프로세스는 중지 상태를 유지했다. 최종 실험 후 GPU 0–7에서 승인된 burner를 복원했다. 실제 새 토큰 생성 기록을 8개 GPU 모두에서 확인했다.

## 재현 자료

- [고정 배치 QPS 표](../sd_pdv_phase11/results/main_qps_sweep.csv)와 [지속 capacity 표](../sd_pdv_phase11/results/sustainable_capacity.csv)
- [5GPU LongBench 부하 곡선](../sd_pdv_phase11/results/figures/serving_qps_dflash_5g_w6.pdf)과 [4GPU Agg TP4 대조](../sd_pdv_phase11/results/figures/serving_qps_dflash_4g_w6.pdf)
- [3GPU 원격 경계와 KV 비용](../sd_pdv_phase11/results/figures/kv_dv_qps_natural_3gpu.pdf) 및 [독립 구성요소 대조](../sd_pdv_phase11/results/figures/high_load_independent_components.pdf)
- [짝지은 routing 대조](../sd_pdv_phase11/results/figures/routing_ablation_matched_sustained.pdf), [개발 대조 표](../sd_pdv_phase11/results/development_policy_comparison.csv), [History 비교](../sd_pdv_phase11/results/figures/historical_capacity_replay.pdf)
- [TP 및 공식 비교 상태](../sd_pdv_phase11/results/baseline_comparison_matrix.csv)와 [원자료 SHA·실행 명령](/home/esjung/external/sd-pdv-phase11-20261214/audit_final/raw_sha256.tsv)
- [GPU 예약 기록](../sd_pdv_phase11/results/gpu_reservations.csv), [보존 검증](../sd_pdv_phase11/results/preservation_receipt.json), [burner 복원 검증](../sd_pdv_phase11/results/burner_final.json)

요청별 결과, 전체 토큰열, 라우팅 결정, 자원 자료 및 실패 로그는 원자료 archive에 보존한다. 공개 결과에는 원문과 전체 토큰열을 넣지 않았다. [재현 절차](../sd_pdv_phase11/README.md)에 집계 및 그림 생성 명령을 기록했다.
