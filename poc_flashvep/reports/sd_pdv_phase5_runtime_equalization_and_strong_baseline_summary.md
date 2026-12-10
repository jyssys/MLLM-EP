# SD-PDV Phase V — Runtime Equalization and Strong Baselines

## 요약

고정한 PV/D 안에서 Runtime 개선을 확인했다. 3GPU DFlash K15에서 실제 다른 요청의 D/V 겹침은 10.79%에서 19.88%로 늘었다. 두 프로파일 모두 5% 계측 관문을 통과했다. 5GPU에서는 고정한 4PV/1D에 Draft Graph를 추가했을 때 10.5 req/s의 단기 Goodput이 3.902→5.236 req/s로 높아졌다. 같은 조건의 Native 2P/3DV는 7.727 req/s였다.

정확성을 통과한 3GPU Graph PV/D는 독립 시작 세 번의 Natural EOS에서 145/384건을 충족했다. Native 2P/1DV는 384/384건이었다. 별도 지속 부하에서 Graph PV/D는 639/1,280건과 3.069 req/s였다. 같은 부하의 Native 2P/1DV는 1,277/1,280건과 6.169 req/s였다. Graph PV/D의 토큰 처리율은 0.66% 낮았지만 Burst 간격 위반이 더 많았다.

4GPU의 9.5 req/s 지속 대조에서는 AR TP2×DP2만 90% 기준을 통과했다. SD가 모든 부하에서 최선은 아니었다. 3/4GPU PD/V와 TP4 기반 비교는 정합성 문제로 보류했다. 이 결과는 해당 배치의 성능 한계를 입증하지 않는다.

## 연구 범위

Phase IV는 동일 GPU 예산에서 Agg와 Native P/DV의 선택이 SLO-goodput을 바꿀 수 있음을 확인했다. DFlash K15, 3GPU, Natural EOS LongBench, 6.4 req/s에서 Native 2P/1DV의 중앙값은 6.139 req/s였다. Agg SD의 5.081 req/s보다 20.8%, Agg AR의 5.247 req/s보다 17.0% 높았다. 세 방식은 같은 N1280 코호트를 독립 서버 시작 세 번에서 평가했다. Agg SD는 TTFT와 E2E p95에서 더 낮았다. 이 결과는 새 PV/D나 PD/V의 이득이 아니다.

Phase V에서는 이전 결론을 지우지 않았다. 같은 vLLM에서 TP 기준선을 확대했다. 하나의 Draft에 여러 Target을 연결하는 경로와 실제 두 코호트 실행을 개선했다. 고정한 배치 안에서의 Runtime 효과와 배치 자체의 효과를 분리했다.

Phase IV 기준 커밋은 `514efa06472ed84630ddb2f656c52c3182b71c49`이다. [Phase I](sd_pdv_motivation_discovery_summary.md), [Phase II](sd_pdv_phase2_runtime_and_motivation_summary.md), [Phase III](sd_pdv_phase3_final_pipeline_investigation_summary.md), [Phase IV](sd_pdv_phase4_architecture_region_and_worker_allocation_summary.md)의 결과를 보존했다. 이전 물리 Trace와 이번 Trace의 모델과 부하가 다르면 수치를 직접 비교하지 않는다. 외부 연구별 실행 범위와 소프트웨어 차이는 [외부 기준선 감사](../sd_pdv_phase5/UPSTREAM.md)에 정리했다.

## 환경과 평가 기준

H100 SXM 80 GB, GPU 0–7을 사용했다. 동일 비교에는 동일한 물리 GPU 집합을 사용했다. Native 환경은 vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1, Transformers 5.19.0, BF16이다. 기본 설정은 Chunked Prefill, CUDA Graph, APC OFF다. Graph OFF와 Batch-invariant Greedy 대조는 별도 설정으로 구분했다.

| 역할 | 체크포인트 | 고정 리비전 |
|---|---|---|
| Target | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| EAGLE3 | AngelSlim/Qwen3-8B_eagle3 | `9629dfce7a4a10564dd48d3e5485c3976095653c` |
| DFlash | z-lab/Qwen3-8B-DFlash-b16 | `9b41424b7109f9c5413454f481b09a82b85333f4` |

Qwen3-8B의 Attention head는 32개다. KV head는 8개다. TP2와 TP4는 실행했다. 균등 TP3와 TP5는 지원하지 않는다. TP4에 전용 Draft GPU를 더한 배치의 예산은 5GPU다. 독립 여러 Target과 한 Target의 여러 TP rank를 구분했다.

Native V2의 Draft TP 요청값과 실제 배치는 같지 않을 수 있다. DFlash와 EAGLE3에서 Target TP2와 Draft TP1을 요청할 수 있었다. 그러나 두 물리 rank의 Draft Attention, Linear, Embedding 및 LM Head에 TP2 모듈이 남았다. DFlash의 rank당 Draft 가시 파라미터는 2,377,230,848 bytes였다. 이 중 1,244,659,712 bytes는 Target과 공유했다. EAGLE3는 각각 1,072,457,728 bytes와 622,329,856 bytes였다. 따라서 이 요청값을 하나의 실제 Draft TP1 배치로 분류하지 않는다.

요청은 정상 완료해야 한다. TTFT는 5초 이하, TPOT는 33 ms/token 이하, 양의 Burst Gap p95는 150 ms 이하여야 한다. E2E 한도는 5초에 요청당 최대 출력 토큰 수 × 33 ms를 더한 값이다. 배치는 Offered 요청 중 90% 이상이 모든 조건을 충족해야 적격이다. 실패와 미완료도 분모에 포함한다.

고정 길이 대조와 Natural EOS를 분리했다. 아래의 16K/128과 1K/512는 각 요청의 입력 토큰 수와 출력 한도다. 자연 종료 코호트에는 문제별 출력 한도가 있다. Goodput은 Offered 도착과 Drain을 포함하는 관측 구간에서 계산했다. 같은 QPS의 짧은 코호트에서 Goodput이 같아도 지속 용량이 같다고 해석하지 않는다.

독립 평가용 데이터는 이전 43개 문제 풀과 대조했다. 최종 풀은 Natural EOS Math/Chat 174개, LongBench 1K/512 175개, Natural EOS LongBench 175개다. 이전 풀과 동일한 원문 ID와 프롬프트 해시는 모두 0개다. 두 LongBench 풀은 원문 170개를 공유한다. 두 풀을 합쳐 독립 문제 350개라고 세지 않는다. 지속 부하용 Natural EOS LongBench는 175개 중 159개를 평가 요청으로 반복한다. 나머지 16개는 Warm-up에 쓴다. 지속 부하에는 별도 도착 순서를 사용한다. 새 고유 문제 159개가 추가된 것은 아니다.

## 구현과 정합성

MineDraft 방식의 핵심 순서를 이식했다. 한 요청은 실제 검증 결과가 도착한 뒤 다음 Draft를 실행한다. 다른 요청은 별도 코호트에서 진행할 수 있다. 하나의 Target 인스턴스 또는 TP 그룹이 Target KV를 유지한다. Draft worker는 자신의 모델과 KV를 유지한다. 두 코호트의 실행은 각각 고정 교대, 준비 순서, 제한된 Prefill 우선순위로 비교했다.

StarSD의 FIFO 정책을 대조군으로 구현했다. 여러 Target의 준비된 요청을 단일 Draft Forward에 합치는 정책은 Phase V의 확장이다. Native proposer와 rejection sampler는 변경하지 않았다. 제어 버퍼의 GPU 간 전송과, Draft 응답 도착 시 남은 Idle 대기에서 깨어나는 경로를 각각 시험했다.

| 실험 | Greedy 결과 | 증거 범위 |
|---|---|---|
| 2GPU Native TP2, EAGLE3 및 DFlash | 두 방식 각각 세 워크로드에서 16/16 | 같은 TP2의 AR 참조 |
| 4GPU Native TP2×DP2, DFlash | 세 워크로드 각각 16/16 | 같은 TP2×DP2의 AR 참조 |
| 2GPU DFlash, 별도 프로세스 비동기 Draft | 1K/512 및 Natural EOS 각각 48/48 | 기존 제어 패킷과 GPU 제어 버퍼 양쪽을 확인 |
| 2GPU EAGLE3, in-process 두 코호트 | 고정·균형 정책 모두 세 워크로드에서 각각 48/48 | 긴 Greedy 정합성. 이 모드의 지연은 일반 Serving 비교에 사용하지 않음 |
| 3GPU DFlash 및 EAGLE3, TP2+Draft 및 2PV/1D | 각 경로의 장문과 Natural EOS 각각 16/16 | 두 코호트 경로. 자신의 Target TP에 맞는 AR 참조 |
| 3GPU DFlash, 동기 2PV/1D Native Draft Graph | 1K/512 및 Natural EOS 각각 48/48 | 정식 PV/D 후보로 고정 |
| 3GPU DFlash, 2PD/1V | 1K/512 19/48, Natural EOS 28/48 | `HOLD_RUNTIME_CORRECTNESS` |
| 3GPU DFlash, 1PD/2V private Draft 사본 | 1K/512 35/48, Natural EOS 37/48 | `HOLD_RUNTIME_CORRECTNESS` |
| 5GPU DFlash, 4PV/1D 동기 및 비동기 경로 | 각 경로의 두 워크로드가 각각 48/48 | 장문과 Natural EOS의 긴 Greedy 대조 |
| 5GPU DFlash, TP4+Draft | Native TP4 DFlash와 세 워크로드 각각 16/16 | TP4 AR 기준은 통과하지 못함 |

TP4의 DFlash와 EAGLE3 Native SD는 서로 세 워크로드에서 각각 16/16건이 일치했다. 신규 TP4+Draft도 같은 TP4 Native SD와 일치했다. 세 경로 모두 같은 TP4 AR과는 16K/128에서 8/16, 1K/512에서 7/16, Natural EOS에서 9/16건만 일치했다. 따라서 신규 원격 Draft만의 오류로 볼 수 없다. 그렇다고 동일 TP의 AR 기준을 통과한 것은 아니다. 원래 TP4 설정은 `HOLD_RUNTIME_CORRECTNESS`로 분류했다.

독립 TP4 AR 시작을 추가했다. 이 시작에서는 Native DFlash와 EAGLE3가 세 워크로드마다 각각 16/16건 일치했다. 첫 AR 참조와 새 AR 참조끼리는 8/16, 7/16, 9/16건이 일치했다. 두 참조는 같은 요청, 도착, 물리 GPU, TP 및 Graph 설정을 사용했다. 새 참조에는 파라미터 스토리지 기록용 Worker가 추가됐다. 이 차이만으로 토큰 차이의 원인을 확정하지 않는다. 뒤의 AR 참조로 바꾸는 것만으로 처음의 불일치를 해제하지 않는다.

Graph OFF의 DFlash는 같은 Graph OFF AR과 세 워크로드마다 각각 16/16건 일치했다. 새 Graph ON AR도 이 Graph OFF AR과 각각 16/16건 일치했다. 따라서 이 대조만으로 Graph가 원인이었다고 볼 수 없다. Custom all-reduce를 끄고 NCCL Ring/Simple을 지정한 DFlash는 같은 모드의 AR과 각각 11/16, 7/16, 10/16건만 일치했다. 이 두 변경은 정합성 진단이다. 정식 성능 순위에 사용하지 않는다.

같은 Native 설정에서 TP4 AR을 N48로 두 번 더 시작했다. AR끼리 전체 출력이 일치한 수는 1K/512에서 20/48, Natural EOS에서 27/48이었다. Native DFlash는 두 번째 AR과 두 조건 모두 48/48건 일치했다. 첫 AR과는 각각 20/48, 27/48건만 일치했다. 이 관측은 원격 Draft를 넣기 전에도 참조가 일관되지 않았음을 확인한다. 정식 TP4 비교를 보류하고, 4GPU AR 지속 대조는 정합성 범위가 확인된 TP2×DP2로 바꿨다.

Native EAGLE3도 두 번째 TP4 AR과 각각 22/48, 30/48건만 일치했다. 5GPU TP4+Draft의 긴 출력은 같은 TP4 Native SD와 DFlash에서 22/48 및 28/48건, EAGLE3에서 16/48 및 21/48건이 일치했다. N16의 일치 결과를 N48로 일반화할 수 없다. 원격 경로의 차이는 남았지만 AR 자체의 불일치도 관측했다. 두 원인을 하나로 합치지 않는다.

2GPU의 첫 in-process DFlash 시도는 1K/512 5/16건, Natural EOS 9/16건만 AR과 일치했다. 다른 물리 GPU에서 다시 실행했을 때는 두 코호트 모두 16/16건이 일치했다. 이 재실행의 제출 슬롯은 여전히 두 개였다. 슬롯 하나로 원인을 분리했다고 해석하지 않는다. 별도 프로세스 경로의 위 N48 결과와 이 경로를 구분한다.

3GPU EAGLE3 2PV/1D의 재반복에서 Natural EOS 3건이 완료되지 않았다. 합류 기한을 확인한 뒤 시간을 다시 읽어 음수 Timeout을 전달하는 경합을 확인했다. 남은 시간을 한 번만 계산하도록 수정했다. 수정 후 16K/128, 1K/512, Natural EOS 모두 각각 16/16건을 완료했다. 세 코호트의 전체 출력 토큰열도 AR과 일치했다. 수정 전 실패를 보존했다.

3GPU 두 PD/V 경로는 더 높은 부하의 별도 N48 관문에서 모두 출력 토큰열이 달라졌다. Phase IV의 다른 부하에서 통과한 N16 결과는 이 관문을 대신하지 않는다. 이 경로의 일반 Serving 결과도 배치 우위의 근거로 사용하지 않는다.

같은 3GPU, 문제, 도착 순서로 Native KV 전달을 대조했다. 두 Native Worker 비율의 AR은 Agg AR과 1K/512 및 Natural EOS에서 각각 48/48건 일치했다. 같은 Worker 비율의 Native DFlash도 해당 Native AR과 각각 48/48건 일치했다. PD/V의 전체 토큰열 차이는 해당 Native AR을 참조해도 그대로 남았다. 따라서 이 조건에서는 Native NIXL 전달만으로 차이를 설명할 수 없다. 원격 Draft 상태, Feature 전달, 스케줄링 중 어느 부분이 원인인지는 분리하지 못했다.

취소 대조에서 EAGLE3는 연결 종료를 처리했다. 기준 요청은 종료 전 9토큰을 방출했다. 나머지 요청이 완료됐다. 같은 서버의 후속 요청도 완료됐다. DFlash 외부 Actor는 12토큰 방출 뒤 취소를 받았다. 나머지 7/7건과 후속 64토큰 요청을 완료했다. 두 결과는 정합성 대조다. Greedy 결과는 확률적 샘플링의 분포 보존을 입증하지 않는다.

TP4+Draft의 Target 가중치는 각 rank에서 4,095,830,016 bytes였다. 네 rank를 합하면 16,383,320,064 bytes다. Target rank에서 별도 Draft 파라미터 스토리지는 관측되지 않았다. 전용 Draft는 자체 GPU에서 실행했다. 따라서 이 배치의 네 Target rank는 네 Target 복제본이 아니다. 이 가중치 집계는 KV 용량이나 최대 VRAM 사용량과 구분한다.

## 실제 물리 D/V 겹침

다음은 CUPTI의 실제 Kernel 구간이다. 다른 요청 ID의 순수 Draft와 순수 Verify가 서로 다른 물리 GPU에서 함께 실행된 시간만 집계했다. Host 작업 제출이나 미사용 시간은 겹침으로 세지 않았다.

| DFlash K15, 1K/512 | 부하와 모드 | D/V 겹침 / 공통 구간 | 최대 계측 변화 | 최대 Clean drift | 판정 |
|---|---|---:|---:|---:|---|
| 3GPU 2PV/1D 동기 | 3.2 req/s, Poisson, Batch-invariant | 1.939 / 17.971 s (10.79%) | 2.39% | 4.43% | QUALIFIED_PHYSICAL_PROFILE |
| 3GPU 2PV/1D 비동기 | 3.2 req/s, Poisson, Batch-invariant | 3.572 / 17.963 s (19.88%) | 1.56% | 2.27% | QUALIFIED_PHYSICAL_PROFILE |
| 3GPU TP2+Draft 비동기 | 2.5 req/s, Constant, Batch-invariant | 2.161 / 17.973 s (12.02%) | 1.35% | 0.93% | QUALIFIED_PHYSICAL_PROFILE |
| 3GPU 2PV/1D 비동기 | 3.2 req/s, Poisson, 일반 실행 | 4.041 / 17.984 s (22.47%) | 4.31% | 3.70% | DIAGNOSTIC_PROFILE: 토큰열 불일치 |
| 3GPU TP2+Draft 비동기 | 3.2 req/s, Poisson, 일반 실행 | 1.514 / 17.983 s (8.42%) | 8.48% | 4.82% | DIAGNOSTIC_PROFILE: TTFT와 토큰열 관문 실패 |

각 적격 관측은 Clean/Profile/Clean에서 128/128건을 정상 완료했다. 세 실행의 출력 토큰열이 일치했다. Dropped record 오류가 없었다. TP2+Draft 행은 2PV/1D 행과 부하와 도착 과정이 다르다. 19.88%와 12.02%의 차이를 같은 조건의 Architecture 이득으로 해석하지 않는다.

두 2PV/1D 행은 동일한 요청 순서, GPU 집합, 전송과 합류 정책을 사용했다. 동기 경로도 다른 Target의 요청 사이에서는 겹칠 수 있었다. 각 Target 안에 두 코호트를 두자 실제 겹침이 10.79%에서 19.88%로 증가했다. Verify Batch는 평균 8.09건에서 5.44건으로 작아졌다. 두 Clean 대조에서 비동기 경로의 TPOT p95는 각각 25.8%, 28.9% 높았다. TTFT p95는 각각 157.546→109.612 ms, 150.713→108.654 ms로 낮아졌다. 모든 요청이 SLO에 도달한 이 조건에서 겹침 증가를 Goodput 우위로 해석하지 않는다.

적격 2PV/1D 관측에서 Verify Forward는 1,639회였다. Verify 요청 수는 Forward당 평균 5.44건, p95 7건이었다. 같은 구간의 순수 Draft Forward는 1,544회였다. Draft Batch는 평균 5.56건, p95 8건이었다. TP2+Draft는 TP rank가 아닌 논리 Target Forward를 한 번만 셌다. 그 관측에서 Verify Batch는 평균 6.28건, p95 8건이었다.

적격 2PV/1D 관측의 순수 Draft는 합산한 GPU 활성 시간의 14.91%였다. 순수 Verify는 70.79%였다. 이 관측에서는 분리해서 표시할 수 있는 순수 Prefill 구간이 없었다. Mixed Forward는 2.880 GPU-s였다. Prefill 수요가 없다고 해석하지 않는다. 이 GPU 시간은 호스트가 관측한 요청 지연이 아니다.

EAGLE3 2GPU의 첫 계측은 기존 고정 파이프라인 0.0413%, 새 in-process 경로 0.0312%의 물리 겹침을 기록했다. 두 행 모두 적격 관문에 실패했다. 이 계측은 새 EAGLE3 스레드가 겹침을 증가시켰다는 근거가 아니다.

EAGLE3 K5, 1K/512, 2.5 req/s Constant, Batch-invariant 조건에서 새 두 코호트 경로를 다시 계측했다. 세 실행은 각각 128/128건을 완료했다. 토큰열은 일치했다. 최대 계측 변화는 3.46%, Clean drift는 1.59%였다. 다른 요청의 물리 D/V 겹침은 0.013570 / 17.987838초(0.0754%)였다. 이 조건은 적격이지만 겹침은 작았다. 다른 모델, GPU 수, 도착 과정을 사용한 DFlash 수치와 직접 비교하지 않는다.

DFlash K15의 2GPU 별도 Actor를 같은 1K/512, 2.5 req/s Constant, Batch-invariant 모드에서 계측했다. 출력은 일치했다. TTFT의 계측 변화 8.28%와 Clean drift 6.61%가 각각 5%를 넘었다. 이 프로파일은 진단으로 남겼다.

3GPU의 동기 2PV/1D에 Draft Graph만 추가한 CUPTI 대조에서도 전체 토큰열은 일치했다. 그러나 최대 계측 변화는 8.17%였다. 겹침 2.111 / 17.961초(11.75%)는 진단 수치다. Graph를 쓰지 않은 적격 10.79%에서 겹침이 늘었다는 근거로 사용하지 않는다.

같은 동기 Graph 경로를 전체 CUPTI 수집 설정으로 독립 시작했다. 최대 계측 변화는 4.67%, Clean drift는 0.69%였다. 세 실행의 128/128건 완료와 전체 토큰열 일치를 확인했다. 적격 관측에서 D/V 겹침은 2.147 / 17.985초(11.94%)였다. 두 계측의 관측 모드는 Batch-invariant Greedy다. 일반 Serving의 처리율과 구분한다.

전체 수집에도 물리 Endpoint를 식별할 수 있는 Peer-copy 레코드는 없었다. 이를 통신이 없었다고 해석하지 않는다. Actor가 기록한 Payload bytes 및 Host 구간을 별도로 보고한다. 이 자료로 전체 임계 경로의 통신 지연을 분리할 수는 없다.

## 고정 배치의 Runtime 변화

3GPU DFlash K15, Natural EOS LongBench, 6.4 req/s, N64에서 2PV/1D 배치를 고정했다.

| 2PV/1D 실행 경로 | SLO 충족 | SLO-goodput |
|---|---:|---:|
| Phase IV 경로 재실행 | 13/64 | 0.903 req/s |
| Phase V의 FIFO 대조 | 26/64 | 1.825 req/s |
| Phase V의 250 μs 제한 합류 | 27/64 | 1.926 req/s |
| Phase V의 두 코호트 | 23/64 | 1.564 req/s |
| Native 2P/1DV | 64/64 | 5.840 req/s |

같은 배치의 Runtime 대조에서는 개선이 관측됐다. 초기 Phase IV 대조와 FIFO 사이에는 전송과 패킹도 달라졌다. 이 차이를 FIFO 하나의 효과라고 해석하지 않는다. FIFO와 250 μs 제한 합류의 차이는 1건이다. 한 번의 시작이므로 합류 정책의 우위는 확인하지 않았다.

Warm-up 이후 제한 합류는 696개 Draft Batch 중 1개에서 서로 다른 Target을 합쳤다. 두 코호트는 1,102개 중 8개에서 합쳤다. 해당 Draft queue wait p95는 5.428 ms와 6.291 ms였다. 두 코호트에서 합류가 늘었지만 SLO-goodput은 더 높지 않았다. Phase IV의 기존 누적 합류율에는 Warm-up이 섞여 있다. 그 수치를 이 분모와 직접 비교하지 않는다.

동일한 6.4 req/s 단기 대조에서 1 ms 제한 대기는 652개 중 1개를 합쳤다. Opportunistic 정책은 691개 중 0개를 합쳤다. 1 ms 대조의 Draft queue wait p95는 6.187 ms였다. Opportunistic 대조는 5.089 ms였다. 합류를 오래 기다려도 이 조건에서는 합류가 충분히 증가하지 않았다.

GPU 제어 버퍼 경로는 기존 Packed control의 CPU 텐서 본문을 Peer 전송으로 옮겼다. 이 경로에서 기록한 제어 텐서의 CPU 본문은 0 bytes였다. 제어 헤더와 응답 토큰 통신은 남았다. 이 경로의 공급 Feature는 확정 토큰당 약 1.203 MB였다. 이 값은 Prefill의 Feature도 포함한다. 반복 Verify 한 라운드의 평균 전송량이 아니다. 제어 본문의 개선은 온라인 배치 우위로 이어지지 않았다.

### Native Draft CUDA Graph 대조

3GPU DFlash K15, Natural EOS LongBench, 6.4 req/s, N64를 유지했다. Draft 프로세스가 실행한 Graph replay를 직접 셌다. Graph를 설정했다는 사실만으로 재생했다고 판정하지 않았다.

| 2PV/1D 경로 | SLO 충족 | SLO-goodput | 합류 Batch | 합류한 요청 행 | Draft queue wait p95 |
|---|---:|---:|---:|---:|---:|
| 동기, 250 μs, Graph OFF | 27/64 | 1.926 req/s | 1/696 | 14/4,830 | 5.428 ms |
| 동기, 250 μs, Draft Graph | 33/64 | 2.621 req/s | 0/803 | 0/4,779 | 3.195 ms |
| 비동기 두 코호트, Graph OFF | 23/64 | 1.564 req/s | 8/1,102 | 88/4,694 | 6.291 ms |
| 비동기 두 코호트, Draft Graph와 Ready wake-up | 25/64 | 1.821 req/s | 28/1,150 | 202/4,650 | 3.678 ms |

Graph를 사용한 두 행에서 각각 803/803, 1,150/1,150개의 Draft Batch가 Full Graph를 재생했다. 계수는 하네스 Warm-up 이후의 구간을 사용한다. 합류한 행은 반복 라운드의 요청 행이다. 고유 사용자 요청 수가 아니다.

동기 경로의 TPOT p95는 46.761→38.732 ms/token으로 낮아졌다. Actor의 평균 Proposer 제출 구간은 8.780→1.462 ms였다. 평균 응답 인코딩 구간은 0.437→2.574 ms로 늘었다. 두 구간은 Host 관측값이다. 이 변화를 GPU 실행 시간이나 전체 임계 경로 절감으로 해석하지 않는다.

비동기 경로에서 합류한 Batch의 비율은 0.73%에서 2.43%로 늘었다. 합류한 요청 행의 비율은 1.87%에서 4.34%로 늘었다. 이 대조는 Graph와 Ready wake-up을 함께 변경했다. 합류 정책 하나의 효과는 아니다. 같은 조건에서 동기 Graph 경로의 합류는 0건이었지만 SLO-goodput이 더 높았다. 합류율은 배치 성능의 대리 지표로 충분하지 않았다.

같은 3GPU에서 1K/512, 14 req/s의 동기 Graph 경로는 64/64건을 충족했다. TPOT p95는 11.457 ms/token, Goodput은 7.483 req/s였다. Agg DP3도 64/64건을 충족했다. TPOT p95는 6.113 ms/token, Goodput은 9.816 req/s였다. 고정 배치의 Runtime 개선은 확인했다. 이 단기 조건에서 신규 배치 자체의 우위는 없었다.

### TP 기반 PV/D와 독립 Target 기반 PV/D

3GPU의 6.4 req/s 자연 종료 대조에서 두 배치에 같은 비동기 정책, Draft Graph 및 Ready wake-up을 적용했다. TP2+Draft는 16/64건, 1.206 req/s를 기록했다. 독립 Target 두 개가 한 Draft를 쓰는 2PV/1D는 25/64건, 1.821 req/s였다. 두 배치 모두 90% SLO 관문을 통과하지 못했다. 동기 Graph 2PV/1D의 33/64건도 적격이 아니었다.

비동기 TP2+Draft의 GPU별 최대 VRAM 표본은 38.490, 37.131, 16.665 GiB였다. 비동기 2PV/1D는 44.410, 44.598, 17.737 GiB였다. 각각 다른 시각의 GPU별 최대값이다. 동시 점유 총량으로 더하지 않는다. TP2의 낮은 메모리 점유가 이 온라인 조건의 Goodput 우위로 이어지지 않았다.

## Native 기준선 관측

2GPU DFlash K15, 1K/512, 3.75 req/s, N64에서 Agg DP2와 Agg TP2는 모두 64/64건이 SLO를 충족했다. TPOT p95는 5.564 ms/token에서 4.297 ms/token으로 감소했다. TTFT p95도 71.390 ms에서 45.730 ms로 감소했다. 같은 두 방식의 16K/128, 1.5 req/s에서는 Agg DP2 47/64건, Agg TP2 38/64건이 SLO를 충족했다. Native P/DV는 64/64건이었다. 장문에서 P/DV의 TTFT p95는 3,505.513 ms였다. 낮은 TPOT와 높은 TTFT가 동시에 나타났다.

별도의 2GPU DFlash K7 N32 대조도 실행했다. 1K/512와 3.75 req/s에서 Agg DP2, Agg TP2 및 Native P/DV는 각각 32/32건을 충족했다. TPOT p95는 각각 4.287, 3.495, 4.176 ms/token이었다. Natural EOS와 3.6 req/s에서는 각각 31/32건, 31/32건, 32/32건이 충족했다. K15 N64와 문제 수 및 시작이 다르다. 두 대조의 차이를 K를 바꾼 효과로 해석하지 않는다.

2GPU DFlash K15, 32K 자연 단답, 0.55 req/s, N32에서도 같은 상충 관계가 나타났다. Native P/DV는 31/32건을 충족했다. Agg DP2는 28/32건, Agg TP2는 21/32건이었다. 기존 PD/V는 30/32건, 별도 Graph Actor PV/D는 13/32건이었다. P/DV와 PD/V의 Goodput은 각각 0.556과 0.537 req/s였다. 5% 이내의 단기 대조다. P/DV의 TTFT p95는 4,493.176 ms였다. Agg DP2의 1,606.010 ms보다 높았다. TPOT p95는 P/DV 8.004 ms/token, Agg DP2 133.080 ms/token이었다. 출력이 짧은 별도 단기 대조다. 이를 장문 생성 전반의 용량으로 해석하지 않는다.

GPU 3–4에서 4K/256과 1K/1024도 확인했다. 앞 조건의 2.5 req/s에서 Agg TP2의 TPOT p95는 3.600 ms/token이었다. Agg DP2의 4.959 ms/token보다 낮았다. TTFT p95는 TP2 181.976 ms, DP2 134.705 ms였다. 뒤 조건의 2.2 req/s에서 TP2는 TTFT와 TPOT가 모두 더 낮았다. 두 조건에서 시험한 다섯 배치는 각각 48/48건을 충족했다. 낮은 SLO 실패율로는 지속 용량 차이를 판단할 수 없다.

별도 Natural EOS Math/Chat N48의 7.2 req/s에서는 Agg TP2가 48/48건을 충족했다. TTFT p95는 48.871 ms, TPOT p95는 2.606 ms/token이었다. 기존 PV/D도 48/48건을 충족했지만 두 지연은 각각 83.916 ms, 3.934 ms/token이었다. 별도 Actor와 Draft Graph를 사용한 PV/D는 39/48건을 충족했다. 이는 이전 Math/Chat 문제를 다시 사용한 대조다. 새 독립 평가의 결과가 아니다.

2GPU DFlash K15에 요청한 총 Target KV 한도를 40 GiB로 맞춘 단기 대조도 수행했다. 실제 할당 바이트, Draft KV 또는 최대 동시 요청 수까지 같았다는 뜻은 아니다. 1K/512와 3.75 req/s에서 네 배치는 각각 48/48건의 SLO를 충족했다. Goodput은 Agg 3.835, P/DV 3.759, PV/D 3.723, PD/V 3.742 req/s였다. Natural EOS와 3.6 req/s에서는 Agg 47/48건, P/DV 48/48건, PV/D 19/48건, PD/V 48/48건이었다. Goodput은 각각 3.825, 3.822, 1.349, 3.732 req/s였다. 이 비교에서 요청 KV 한도를 맞춰도 자연 종료 PV/D의 SLO 손실은 남았다.

4GPU DFlash K15, Natural EOS LongBench, 9.5 req/s에서 같은 GPU 4–7의 Native 기준선을 한 번씩 시작했다.

| Native 배치 | SLO 충족 | SLO-goodput | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|
| Agg SD DP4 | 59/64 | 7.188 req/s | 493.539 ms | 12.290 ms/token | 3,265.139 ms |
| Agg SD TP2×DP2 | 62/64 | 8.026 req/s | 460.101 ms | 11.076 ms/token | 3,171.670 ms |
| Native 2P/2DV, 각 Worker TP1 | 64/64 | 7.393 req/s | 1,038.951 ms | 8.267 ms/token | 2,812.007 ms |
| Native P TP2 / DV TP2 | 64/64 | 7.537 req/s | 1,319.078 ms | 7.137 ms/token | 2,881.237 ms |
| Agg SD TP4, 정합성 보류 | 64/64 | 8.826 req/s | 445.421 ms | 12.673 ms/token | 3,560.554 ms |

적격 단기 후보 중 TP2×DP2의 Goodput이 가장 높았다. Native P TP2 / DV TP2의 TPOT p95가 가장 낮았다. 어느 하나를 모든 성능 지표의 승자로 보지 않는다. 같은 4GPU에서 1K/512와 17 req/s의 TP2×DP2도 64/64건을 충족했다. Goodput은 12.647 req/s였다. DP4는 64/64건과 11.323 req/s였다. 짧은 비교의 결과이므로 지속 부하에서 재확인한다.

4GPU의 Native P TP2 / DV TP2는 1K/512와 Natural EOS의 Batch-invariant N48 관문을 각각 48/48건 통과했다. 같은 배치의 AR을 기준으로 비교했다. 이 AR도 두 조건에서 각각 48/48건이 Agg TP2×DP2 AR과 일치했다. 이 결과는 TP4 관문과 별개다.

3GPU에서 비대칭 Native TP도 검사했다. P TP2 / DV TP1과 P TP1 / DV TP2는 모두 Native NIXL을 사용했다. 각 배치를 같은 비대칭 TP의 AR과 비교했다. DFlash와 EAGLE3는 세 워크로드에서 각각 16/16건을 통과했다. 이 구성은 균등 TP3가 아니다.

3GPU DFlash K15, 6.4 req/s 자연 종료 N64에서 P TP1 / DV TP2는 64/64건과 5.448 req/s였다. TPOT p95는 5.460 ms/token이었다. Native 2P/1DV TP1의 10.124 ms/token보다 낮았다. 그러나 Goodput은 2P/1DV의 5.755 req/s와 Agg DP3의 5.844 req/s보다 낮았다. P TP2 / DV TP1은 같은 조건에서 23/64건과 1.773 req/s였다. 단기 결과이므로 비대칭 TP 하나를 모든 워크로드의 정식 우위로 선택하지 않는다.

5GPU DFlash K15의 Natural EOS LongBench, 10.5 req/s, N48에서 다음을 관측했다.

| 배치 | SLO 충족 | SLO-goodput | TTFT p95 | TPOT p95 |
|---|---:|---:|---:|---:|
| Agg SD DP5 | 45/48 | 7.144 req/s | 466.137 ms | 9.205 ms/token |
| Native 2P/3DV | 48/48 | 7.727 req/s | 1,283.665 ms | 5.937 ms/token |
| Native 3P/2DV | 48/48 | 7.499 req/s | 754.921 ms | 8.241 ms/token |
| Agg AR DP5 | 48/48 | 5.712 req/s | 454.997 ms | 13.616 ms/token |
| 4PV/1D 비동기 | 37/48 | 3.607 req/s | 615.176 ms | 27.478 ms/token |
| TP4+Draft 비동기, 정합성 보류 | 43/48 | 5.258 req/s | 888.892 ms | 29.027 ms/token |

Agg SD의 TTFT가 Native 2P/3DV보다 낮았다. Native 2P/3DV의 TPOT가 더 낮았다. 이 비교는 한 번의 단기 시작이다. TP4+Draft 행은 같은 TP4 AR 정합성 관문을 통과하지 못했으므로 Architecture 순위에 사용하지 않는다.

같은 입력 순서와 GPU에서 4PV/1D의 동기 경로도 시작했다. 8.0 req/s에서 40/48건, 10.5 req/s에서 36/48건이 SLO를 충족했다. 비동기 경로는 각각 32/48건과 37/48건이었다. 이 두 부하에서는 어느 실행 정책도 90%에 도달하지 못했다.

동기 4PV/1D의 Draft Graph를 같은 입력 순서에서 다시 비교했다. 첫 Graph 화면에서는 Warm-up 수가 달라 평가 프롬프트가 이동했다. 그 실행은 짝 비교에서 제외했다. Warm-up 12건으로 다시 실행했다. 프롬프트 순서와 도착 지문이 기존 동기 경로와 Native 기준선에 일치했다.

| Offered 부하 | 동기 Graph OFF | 동기 Draft Graph | 최선의 적격 Native 대조 |
|---:|---:|---:|---:|
| 8.0 req/s | 40/48 · 4.046 req/s | 43/48 · 5.136 req/s | Agg SD DP5: 48/48 · 7.021 req/s |
| 10.5 req/s | 36/48 · 3.902 req/s | 39/48 · 5.236 req/s | 2P/3DV: 48/48 · 7.727 req/s |

같은 배치에서 Graph를 사용한 Goodput은 두 부하에서 각각 약 26.9%, 34.2% 높았다. 실제 Draft Graph는 각각 1,139/1,139 및 972/972개의 Batch에서 재생됐다. Draft queue wait p95는 6.539→3.277 ms 및 4.927→3.225 ms였다. 배치 합류는 각각 121/976→184/1,139 및 121/898→125/972였다. 이 비율은 Warm-up 이후이며, 요청 행의 합류 비율과 다르다.

Graph 경로의 43/48건은 89.58%다. 두 부하 모두 정해진 90%에 미달했다. Runtime 개선을 확인한 결과다. 새 5GPU 배치가 Native 기준선보다 유리하다는 결과는 아니다.

### 4GPU Shared Drafter 대조

GPU 4–7에서 DFlash K15의 동기 3PV/1D를 사용했다. Draft Graph 경로는 장문과 Natural EOS에서 각각 48/48건의 전체 Greedy 토큰열이 같은 TP1 AR 참조와 일치했다. AR 참조는 다른 물리 GPU에서 실행했다. 성능 비교에서는 실제 GPU 집합, Warm-up 16건, 요청 순서와 도착 순서를 일치시켰다.

| 워크로드 | 3PV/1D Graph OFF | 3PV/1D Draft Graph | 최고 적격 Native 대조 |
|---|---:|---:|---:|
| Natural EOS, 8.0 req/s | 41/64 · 3.318 req/s | 42/64 · 3.990 req/s | Agg SD TP2×DP2: 63/64 · 7.237 req/s |
| Natural EOS, 9.5 req/s | 32/64 · 2.960 req/s | 38/64 · 3.936 req/s | Agg SD TP2×DP2: 62/64 · 8.026 req/s |
| 1K/512, 17 req/s | 64/64 · 6.922 req/s | 64/64 · 8.929 req/s | Agg SD TP2×DP2: 64/64 · 12.647 req/s |

같은 배치의 9.5 req/s Goodput 개선은 약 33.0%였다. 자연 종료의 두 부하에서는 Graph를 사용해도 90%에 미달했다. 1K/512에서는 64/64건을 충족했지만 적격 Native 기준선의 Goodput을 넘지 못했다. 각 조건은 한 번의 시작이다.

세 조건에서 각각 1,195/1,195, 1,039/1,039, 1,221/1,221개 Draft Batch가 실제 Full Graph를 재생했다. 서로 다른 Target을 합친 Batch는 각각 25, 10, 25개였다. 이 계수는 Warm-up 이후 값이다.

### EAGLE3 대조

EAGLE3 K5, 3GPU의 6.4 req/s 자연 종료 N64에서는 Agg DP3가 62/64건과 5.448 req/s를 기록했다. Native 2P/1DV는 64/64건과 5.339 req/s였다. 두 Goodput은 5% 안이다. 1P/2DV는 64/64건을 충족했다. TPOT p95는 6.601 ms/token으로 두 Native 비교군보다 낮았다. TTFT p95는 2,480.975 ms로 더 높았다.

같은 EAGLE3 대조에서 TP2+Draft는 32/64건과 1.828 req/s였다. 2PV/1D는 29/64건과 1.594 req/s였다. 모두 64건을 완료했다. 두 구현은 이 단기 조건에서 Native 배치보다 높은 SLO-goodput을 보이지 않았다. DFlash의 독립 반복 결론을 이 EAGLE3 대조에 적용하지 않는다.

2GPU, 16K/128, 1.5 req/s의 Native P/DV에서 EAGLE3 K3와 K7은 모두 32/32건을 충족했다. TPOT p95는 각각 6.815 및 8.741 ms/token이었다. 자연 종료 3.6 req/s에서는 각각 8.178 및 7.673 ms/token이었다. 이 작은 대조에서는 입력 조건에 따라 지연 순서가 달라졌다. K 하나를 일반적인 최적으로 선택하지 않는다.

EAGLE3 K5의 두 코호트 경로도 GPU 6–7의 같은 64개 요청으로 비교했다. Natural EOS LongBench의 3.6 req/s 결과다. 모든 배치가 64건을 정상 완료했다.

| 배치 | SLO 충족 | SLO-goodput | TTFT p95 | TPOT p95 |
|---|---:|---:|---:|---:|
| Agg SD DP2 | 61/64 | 3.432 req/s | 487.477 ms | 12.089 ms/token |
| Agg SD TP2 | 62/64 | 3.628 req/s | 381.234 ms | 23.076 ms/token |
| Native P/DV | 64/64 | 3.540 req/s | 899.434 ms | 8.506 ms/token |
| 기존 PV/D | 21/64 | 1.094 req/s | 875.618 ms | 44.969 ms/token |
| 기존 PD/V | 64/64 | 3.338 req/s | 1,349.129 ms | 10.622 ms/token |
| PV/D 두 코호트, 고정 | 17/64 | 0.769 req/s | 1,727.425 ms | 48.405 ms/token |
| PV/D 두 코호트, Prefill-aware | 20/64 | 0.945 req/s | 1,400.278 ms | 58.088 ms/token |

Prefill-aware 경로는 고정 경로보다 3건 더 충족했다. TPOT p95는 더 높았다. 기존 PV/D나 Native 기준선보다 높은 Goodput을 기록하지 못했다. 16K/128와 1.5 req/s에서는 두 새 경로 모두 1/64건만 충족했다. Native P/DV는 64/64건이었다. 1K/512와 3.75 req/s에서는 일곱 배치 모두 64/64건이었다. 두 새 PV/D의 Goodput은 3.104와 3.181 req/s였다. Agg TP2의 3.873 req/s보다 낮았다. 이 표는 단기 대조다. EAGLE3의 지속 용량을 대신하지 않는다.

## 4GPU PD/V 병목 재현

동일한 DFlash K15 Natural EOS LongBench 도착 순서를 재사용했다. Offered QPS는 9.5였다. 1,792건은 191.538초 동안 도착했다. 이전 Phase IV의 병목을 재현하는 대조다. 신규 Held-out 테스트가 아니다. 기존 PD/V 결과는 대기열 진단으로만 사용한다.

| 배치 | 정상 완료 | SLO 충족 | SLO-goodput | TTFT p95 | Prefill queue 기울기 | 소비자 queue 기울기 |
|---|---:|---:|---:|---:|---:|---:|
| Native 2P/2DV | 1,791/1,792 | 1,510/1,792 | 7.655 req/s | 6,050.283 ms | −0.128 req/s | −0.001 req/s |
| 기존 2PD/2V | 1,792/1,792 | 159/1,792 | 0.663 req/s | 40,845.743 ms | +1.562 req/s | −0.004 req/s |

기존 2PD/2V에서는 도착 순서 첫 448건 중 159건만 SLO를 충족했다. 뒤의 세 구간은 각각 0/448건이었다. Prefill 대기열은 누적됐다. 소비자 대기열은 거의 증가하지 않았다. 두 배치 모두 이 실행의 90% 배치 적격 기준을 충족하지 못했다.

별도의 고정 작업 Replay에서 P와 D를 함께 실행했을 때 Draft p95는 단독 전후 기준의 1.678배였다. Draft co-run 표본은 2,050개였다. Prefill co-run 표본은 20개로, 등록된 최소 32개에 미달했다. 따라서 이 결과는 Draft의 자원 경쟁을 보인다. 위의 온라인 Prefill 대기열 증가 전부를 설명하지는 않는다.

45초 구간을 사용한 재대조에서는 Prefill co-run 표본 37개와 Draft co-run 표본 3,680개를 확보했다. 동일한 DFlash 고정 작업을 재생했다. 단독 전후의 p95 평균 대비 Prefill은 653.964→1,197.479 ms(1.831배), Draft는 5.745→9.831 ms(1.711배)였다. 단독 전후의 차이는 각각 0.279%와 0.00011%였다. 이 수치는 Offline Replay의 자원 경쟁이다. 실제 Online 큐에는 KV 전달, Host dispatch와 반복 피드백도 포함된다.

### Prefill 토큰 한도 대조

같은 9.5 req/s 반복 trace의 앞 128건으로 Prefill Worker의 Batch 토큰 한도만 조정했다. Native에도 같은 한도를 적용했다. 세 한도에서 두 배치 모두 128/128건을 충족했다.

| Prefill 한도 | Native 2P/2DV Goodput | 2PD/2V Goodput | 2PD/2V TTFT p95 |
|---:|---:|---:|---:|
| 2,048 | 7.244 req/s | 6.499 req/s | 4,492.196 ms |
| 8,192 | 7.336 req/s | 6.690 req/s | 3,977.485 ms |
| 16,384 | 7.352 req/s | 6.756 req/s | 3,860.678 ms |

등록한 우선순위로 16,384를 고정했다. 기존 8,192보다 Goodput은 0.99% 높았다. 상승폭은 단기 비교에서 작다. N128에서 모두 128/128건을 충족한 사실은 N1792에서의 지속 적격성을 보장하지 않는다.

고정한 한도를 사용하여 GPU 0–3에서 Batch-invariant Greedy를 대조했다. Native 2P/2DV AR은 Agg AR과 두 조건 모두 48/48건의 전체 토큰열이 일치했다. DFlash 2PD/2V는 Native 2P/2DV AR과 1K/512에서 19/48건, Natural EOS에서 27/48건만 일치했다. 두 PD/V 코호트 모두 요청 48건을 완료했다. 완료 여부는 출력 정합성을 보장하지 않는다. 이 설정은 지속 성능 평가로 승격하지 않았다.

3GPU 2PD/1V와 4GPU 2PD/2V의 문제 순서는 같았다. 도착 간격과 배치는 달랐다. 1K/512에서 두 경로에 공통으로 불일치한 29건은 첫 불일치 위치와 그 위치의 두 토큰 ID가 모두 같았다. Natural EOS에서도 3GPU에서 불일치한 20건이 4GPU에서 같은 위치와 토큰으로 반복됐다. 4GPU에서 불일치가 1건 더 있었다. 일부는 첫 출력 토큰부터 달랐다. 두 경로에서 재현된 증상이다. 어느 상태 갱신이 원인인지는 확인하지 못했다.

Producer의 Draft를 생략한 첫 진단은 시작 전에 실패했다. Prefill-only Engine에 Speculative 요청 계측 옵션이 남아 있었다. Producer에서 그 옵션만 제거했다. Verify Worker의 계측 옵션은 유지했다.

수정한 진단의 서버는 초기화됐다. 그러나 Warm-up의 NIXL 연결은 호환성 해시가 일치하지 않아 실패했다. 연결 검사를 비활성화하지 않았다. Producer에서 Draft를 생략했을 때의 온라인 성능은 측정하지 못했다.

같은 물리 GPU에서 CUDA Graph를 끄고 N48 정합성을 다시 검사했다. Native DFlash 2P/2DV는 같은 모드의 AR과 두 코호트 모두 48/48건이 일치했다. DFlash 2PD/2V는 기존 8,192 한도와 선택한 16,384 한도에서 각각 1K/512 19/48건, Natural EOS 27/48건이 일치했다. 16,384 한도의 Graph ON과 OFF에서 불일치한 요청은 각각 29건과 21건이었다. 모든 불일치의 첫 위치와 토큰 쌍이 일치했다. 이 조건에서는 Graph를 끄는 것으로 오류가 해결되지 않았다. 해당 실행은 정합성 진단으로만 남겼다.

## 3GPU 독립 시작 세 번

DFlash K15의 동기 2PV/1D와 Native Draft Graph를 개발 데이터에서 고정했다. 개발 자연 종료의 6.4 req/s에서 이 경로는 적격 PV/D가 없을 때의 비교 후보였다. 새 데이터의 결과로 설정을 바꾸지 않았다. Native TP1 워커 비율과 AR도 같은 물리 GPU 0–2와 도착 순서에서 비교했다.

각 시작은 128건을 제출했다. 모든 표의 Goodput과 p95는 시작별 요약값의 중앙값이다. 세 시작의 요청을 합쳐 p95를 다시 계산하지 않았다.

### Natural EOS LongBench, 6.4 req/s

| 배치 | SLO 충족 | 적격 시작 | SLO-goodput | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|---:|
| Agg SD DP3 | 332/384 | 1/3 | 5.385 req/s | 686.502 ms | 18.095 ms/token | 3,927.175 ms |
| Native SD 2P/1DV | 384/384 | 3/3 | 6.290 req/s | 1,363.801 ms | 12.122 ms/token | 4,345.889 ms |
| Native SD 1P/2DV | 295/384 | 1/3 | 3.914 req/s | 5,686.209 ms | 5.658 ms/token | 6,585.696 ms |
| Agg AR DP3 | 357/384 | 2/3 | 5.267 req/s | 736.619 ms | 27.904 ms/token | 9,019.107 ms |
| Native AR 2P/1DV | 379/384 | 3/3 | 4.961 req/s | 2,677.324 ms | 20.713 ms/token | 10,938.835 ms |
| Graph PV/D | 145/384 | 0/3 | 2.053 req/s | 1,636.102 ms | 44.430 ms/token | 9,819.970 ms |

Graph PV/D는 384/384건을 완료했다. 각 시작의 SLO 충족 수는 70, 44, 31건이었다. 중앙 Goodput은 Native 2P/1DV보다 67.4% 낮았다. 확정 토큰 처리율의 중앙값은 각각 1,347.589와 1,435.346 tokens/s였다. 약 6.1% 차이다. 토큰 처리율 차이만으로 SLO-goodput 차이를 설명할 수 없다.

### 고정 1K/512, 14 req/s

| 배치 | SLO 충족 | 적격 시작 | SLO-goodput | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|---:|
| Agg SD DP3 | 384/384 | 3/3 | 12.914 req/s | 66.524 ms | 5.201 ms/token | 2,711.328 ms |
| Native SD 2P/1DV | 384/384 | 3/3 | 10.344 req/s | 2,099.465 ms | 8.471 ms/token | 5,478.712 ms |
| Native SD 1P/2DV | 384/384 | 3/3 | 12.843 req/s | 176.666 ms | 5.183 ms/token | 2,776.735 ms |
| Agg AR DP3 | 384/384 | 3/3 | 10.511 req/s | 61.629 ms | 9.195 ms/token | 4,747.261 ms |
| Native AR 2P/1DV | 207/384 | 0/3 | 3.100 req/s | 8,845.938 ms | 9.888 ms/token | 13,253.208 ms |
| Graph PV/D | 384/384 | 3/3 | 11.124 req/s | 136.086 ms | 11.293 ms/token | 5,886.562 ms |

이 조건에서는 Agg SD와 Native 1P/2DV의 중앙 Goodput이 0.55% 차이였다. 두 Native 배치를 근소 범위로 분류한다. Graph PV/D는 SLO를 충족했지만 Agg SD보다 Goodput이 13.9% 낮았다. TTFT와 TPOT p95도 더 높았다.

자연 종료에서 2P/1DV가 높은 Goodput을 보였다. 고정 1K/512에서는 1P/2DV와 Agg SD가 더 높은 Goodput을 보였다. 이는 워크로드와 등록 부하가 함께 바뀐 대조다. 길이 또는 QPS 하나의 효과라고 단정하지 않는다.

## 3GPU 지속 부하

고정한 Graph PV/D와 세 Native 기준선을 GPU 4–6에서 다시 시작했다. DFlash K15 Natural EOS LongBench와 설정 QPS 6.4를 사용했다. 각 방식에 같은 순서로 1,280건을 제출했다. 실제 도착 구간은 205.665초였고 실현 도착률은 6.219 req/s였다. 이 지속 대조는 배치당 한 번의 독립 시작이다. 앞의 N128 세 시작과 합치지 않는다.

| 배치 | 정상 완료 | SLO 충족 | SLO-goodput | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|---:|
| Native SD 2P/1DV | 1,280/1,280 | 1,277/1,280 | 6.169 req/s | 975.942 ms | 10.550 ms/token | 3,663.430 ms |
| Agg SD DP3 | 1,280/1,280 | 1,226/1,280 | 5.934 req/s | 525.380 ms | 11.766 ms/token | 3,087.406 ms |
| Agg AR DP3 | 1,280/1,280 | 1,252/1,280 | 5.989 req/s | 523.128 ms | 20.312 ms/token | 7,757.125 ms |
| Graph PV/D 2PV/1D | 1,280/1,280 | 639/1,280 | 3.069 req/s | 978.318 ms | 32.859 ms/token | 8,139.574 ms |

Graph PV/D의 Goodput은 Native 2P/1DV보다 50.2% 낮았다. 확정 토큰 처리율은 1,403.900 tokens/s였다. Native의 1,413.251 tokens/s보다 0.66% 낮았다. 일반 완료율과 토큰 총량은 SLO-goodput 차이를 설명하지 못했다.

계측 카운터의 Draft 수락률은 Graph PV/D 14.77%, Native 2P/1DV 14.63%였다. 확정 토큰당 Verify 라운드는 각각 0.312와 0.316이었다. Graph PV/D에서 전체 라운드가 더 늘어났다는 증거는 없었다. 이 카운터는 라운드마다 실제 대기한 시간까지 설명하지 않는다.

Graph PV/D에서 638/1,280건은 요청별 positive burst gap p95 관문을 위반했다. TPOT 관문도 62/1,280건에서 실패했다. 두 수에는 중복이 있다. TTFT 및 요청별 E2E 마감 위반은 없었다. 모든 양의 Burst 간격을 합친 p99는 Graph PV/D 253.348 ms, Native 2P/1DV 120.329 ms였다. 이 통계는 요청별 p95 관문의 분모와 다르다.

도착 순서의 각 320건 중 Graph PV/D는 127, 202, 149, 161건이 SLO를 충족했다. Native 2P/1DV는 319, 320, 319, 319건이었다. Graph PV/D의 Native Engine 대기열 기울기는 중간 도착 구간에서 약 −0.00015 req/s였다. 이 지표는 분리된 Draft 큐와 요청 내부의 반복 대기를 합하지 않는다. 해당 대기열이 안정적이라는 사실만으로 Burst 지연이 낮다고 해석하지 않는다.

Native 세 후보의 SLO-goodput 차이는 5% 이내였다. Native 2P/1DV는 SLO를 가장 많이 충족했고 TPOT p95도 가장 낮았다. Agg SD의 TTFT와 E2E p95는 Native 2P/1DV보다 낮았다. 이 지속 대조만으로 세 Native 후보의 전체 순위를 확정하지 않는다.

## 4GPU Native 지속 기준선

GPU 0–3에서 같은 1,792건의 이전 Pressure trace를 사용했다. 설정 QPS는 9.5였다. 실제 도착 구간은 191.538초였고 실현 도착률은 9.351 req/s였다. Stage TP2에는 전용 Drafter나 원격 Draft가 없다.

| 배치 | SLO 충족 | SLO-goodput | TTFT p95 | TPOT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|
| Native SD 2P/2DV TP1 | 1,510/1,792 | 7.655 req/s | 6,050.283 ms | 10.180 ms/token | 7,792.201 ms |
| Agg SD TP2×DP2 | 1,456/1,792 | 7.545 req/s | 667.933 ms | 36.149 ms/token | 6,734.879 ms |
| Native SD P TP2 / DV TP2 | 147/1,792 | 0.615 req/s | 43,776.968 ms | 9.644 ms/token | 45,542.970 ms |
| Agg AR TP2×DP2 | 1,627/1,792 | 8.286 req/s | 2,225.110 ms | 37.550 ms/token | 14,406.345 ms |

이 대조의 Native 후보 중 AR TP2×DP2만 90% 기준을 충족했다(90.79%). AR은 1,792건을 모두 완료했다. Goodput은 Native SD 2P/2DV보다 8.25% 높았다. 다만 TPOT와 E2E p95는 Native SD 2P/2DV보다 높았다.

Native P TP2 / DV TP2는 1,792건을 모두 완료했다. Prefill 대기열은 중간 도착 구간에서 +1.668 req/s 증가했다. 소비자 대기열은 +0.006 req/s였다. 첫 448건 중 147건이 SLO를 충족했다. 뒤의 세 구간은 각각 0/448건이었다. 이 구성은 별도 N64 대조에서는 64/64건을 충족했다. N64 대조는 다른 물리 GPU 집합과 짧은 도착 순서를 사용했다. 차이를 실행 길이 하나에만 귀속하지 않는다.

Native P TP2 / DV TP2에도 Prefill 큐가 쌓였다. 따라서 큐 누적 현상은 원격 Draft를 사용한 PD/V에서만 발생한 것이 아니다. 이 비교에서 TP rank 수와 Prefill Worker 수가 함께 바뀌었다. TP 커널과 Worker 수의 개별 효과는 분리하지 못했다.

## 해석 범위

- 고정 2PV/1D의 실제 D/V 겹침을 높였다. 이 변화와 함께 Verify Batch가 작아졌다. 겹침만으로 높은 사용자 Goodput을 보장하지 못했다.
- 고정 2PV/1D와 4PV/1D의 Draft Graph는 선택된 조건에서 실행 비용을 줄였다. 여러 Target을 합친 Batch의 수는 모든 조건에서 늘지 않았다. Graph와 합류 정책은 별도 효과다.
- 물리 계측과 일반 Serving은 서로 다른 실행이다. Batch-invariant 계측의 겹침 비율을 Natural EOS 일반 Serving에 그대로 적용하지 않는다. Replay의 자원 경쟁 수치도 온라인 임계 경로의 지연값이 아니다.
- 2–5GPU의 비교는 등록된 모델과 배치에서 수행했다. GPU별 승자 지도는 동일 GPU 수 안의 실측 비교다. 서로 다른 QPS와 문제를 사용한 셀로 GPU 수 자체의 인과 효과를 추정하지 않는다.
- MineDraft와 StarSD의 주요 실행 원리를 시험했다. 원본과 동일한 외부 기준선 전부를 구축한 것은 아니다. SwiftSpec은 코드·환경 감사만 완료했다. 따라서 이 세 연구 전체보다 성능이 높거나 낮다는 결론은 내리지 않는다.
- 새로운 Full PDV 튜닝, 6/8GPU, APC ON 비교 및 stochastic exactness는 측정하지 않았다. 임계 경로에 노출된 GPU 간 통신 시간도 전 구간에서 분리하지 못했다. 계측 가능한 Payload와 별도 Host 구간을 보존했다.

## 최종 판정

정합성과 같은 GPU 예산의 비교를 통과한 PV/D에 대해서는 `NO_GO_NEW_PLACEMENT_OPTIMIZED`다. 이 판정은 이번 Qwen3-8B, EAGLE3/DFlash 및 등록된 2–5GPU 조건에 한정한다. 실제 겹침과 Graph 실행은 개선됐다. 그러나 새 배치가 가장 강한 적격 Native 기준선을 넘는 조건을 확인하지 못했다. 3GPU Natural EOS는 독립 시작 세 번과 별도 지속 부하에서 같은 방향을 보였다. 4/5GPU 결과는 단기 대조다.

3/4GPU PD/V와 4GPU Native TP4 및 5GPU TP4+Draft는 `HOLD_RUNTIME_CORRECTNESS`다. 이 보류를 해당 배치의 성능 NO-GO로 사용하지 않는다. 4GPU PD/V의 다음 정합성 진단은 고정한 최초 불일치 요청의 KV와 Feature 상태를 원격 Draft 직전·직후에 대조하는 것이다. 현재 증거로 추가 폭넓은 PD/V Sweep은 권하지 않는다.

동일 GPU 예산에서 Native Agg, Stage TP, P/DV Worker 비율 및 AR/SD 선택의 필요성은 남아 있다. 후속 배치 선택기가 필요하다면 먼저 이 적격 후보만 비교한다. 입력 분포와 Burst 기준을 고정한다. 짧은 시험을 통과한 조건도 지속 부하에서 다시 확인한다. 새로운 PV/D나 PD/V를 우선 배치하는 Optimizer를 만들 근거는 아직 없다.

## 비용, 산출물 및 상태 보존

캠페인 시작에서 마지막 GPU 스코프 종료까지 4시간 50분 29초였다. 총 예약 비용은 32.521 GPU-hours였다. 모델 시작, Warm-up, 실험, Drain 및 스코프의 burner 재시작까지 포함한다. 대기 중에만 동작한 burner 비용은 제외한다.

예약 기록 73개 중 68개가 실제 시작했다. 43개는 수집을 마쳤고 25개는 실행 명령 실패로 끝났다. 5개는 예약 전에 취소했다. 시작한 명령 186개 중 31개가 0이 아닌 종료 코드를 반환했다. 스코프와 실행 명령은 집계 단위가 다르다.

요청 결과가 남은 실행 구성은 258개다. 일반 Serving 코호트는 325개다. 정합성과 계측 모드까지 합친 코호트는 588개다. 이 코호트에는 Warm-up을 제외한 Offered 요청 45,776건과 정상 완료 45,770건이 들어 있다. 외부 기준선 데모와 고정 작업 Replay는 이 요청 집계에서 제외했다. 물리 계측은 분석할 수 있는 11개 중 5개가 적격이었다. 자동 짝 정합성 집계는 153개 중 120개가 일치했다. 정식 후보의 개별 관문은 별도로 기록했다. 단위 테스트는 16개를 통과했다.

- [짝 비교 요약 CSV](../sd_pdv_phase5/artifacts/matched_summary.csv)와 [코호트별 측정 CSV](../sd_pdv_phase5/artifacts/serving.csv)는 SLO, 완료율, 지연, 처리율 및 GPU당 Goodput을 구분한다. 짝 비교는 103개 실측 코호트의 79개 배치 요약을 담는다.
- [Figure 10종](../sd_pdv_phase5/artifacts/figures/)은 PNG와 Vector PDF로 제공한다. [물리 GPU Timeline](../sd_pdv_phase5/artifacts/figures/02_physical_overlap.html)은 HTML로도 제공한다. 실제 CUPTI 구간을 사용했으며 추정치로 채우지 않았다.
- [예약 장부](../sd_pdv_phase5/artifacts/gpu_reservations.csv), [실행 명령](../sd_pdv_phase5/artifacts/executed_invocations.jsonl), [소스 해시](../sd_pdv_phase5/artifacts/source_hashes.json) 및 [원자료 체크섬](../sd_pdv_phase5/artifacts/raw_receipts_sha256.tsv)을 보존했다. 전체 원자료와 Trace는 `/home/esjung/external/sd-pdv-phase5-20261211`에 있다. [재현 방법](../sd_pdv_phase5/README.md)에서 실행과 그림 생성 절차를 확인할 수 있다.
- 기존 Checkout과 Phase IV의 Git index가 보존됐다. TTS-PDV의 `a80c1bba119`와 `resume_batch.json`은 변경하지 않았다. 세 중지 프로세스도 재개하지 않았다. [보존 확인](../sd_pdv_phase5/artifacts_config/preservation_final.json)을 남겼다.
- GPU 0–7에서 승인된 burner를 복원했다. 관측을 시작한 뒤 각 GPU의 새 토큰 생성 로그를 확인했다. [복원 확인](../sd_pdv_phase5/artifacts_config/burner_final.json)을 남겼다.
