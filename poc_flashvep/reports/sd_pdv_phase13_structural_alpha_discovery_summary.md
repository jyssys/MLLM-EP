# SD-PDV Phase XIII — P/DV 구조 최적화 탐색

## 핵심 발견

**판정: `CONDITIONAL_ONLINE_BENEFIT`.** EAGLE3 K5의 16K/128에서 Prefill 병목을 완화했다. 1.925 req/s에서 두 독립 실행 모두 384/384건이 엄격한 스트리밍 SLO를 충족했다. 두 번째 실행의 TPOT p95는 두 기준선 대비 5%를 넘게 증가했다. 따라서 무조건적인 성공으로 판정하지 않았다.

가장 유망한 후보는 **EAGLE3 Prefill의 Native KV 쓰기에서 실행을 끝내는 경로**다. 전용 P GPU는 Target과 Draft KV를 전달한다. 그 뒤의 Draft attention 결과, MLP 결과, 제안 토큰은 이 handoff 계약에서 사용하지 않는다. 후보는 Native 연산으로 KV를 쓴 다음에만 종료한다. DV GPU의 반복 Draft와 Verify는 바꾸지 않는다.

두 물리 H100으로 1P/1DV를 구성했다. Target은 Qwen3-8B다. EAGLE3 K5와 DFlash K15는 고정했다. vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1을 사용했다. BF16, CUDA Graph, Chunked Prefill, batch token budget 8192를 유지했다. Prefix 실험을 제외하면 APC는 껐다. [방법](../sd_pdv_phase13/METHOD.md) · [평가 계약](../sd_pdv_phase13/EVALUATION.md)

## 구조적 현상과 한계

| 탐색 | 확인한 사실 | 판정의 범위 |
|---|---|---|
| A1 — Handoff 표현 | 32K의 DFlash context 재생에서 Draft KV 671,088,640 B를 fused feature 268,435,456 B로 줄였다. KV 복사 중앙값은 1.770 ms였다. Feature 복사와 DV 재구성은 6.990 ms였다. | 실제 가중치를 사용한 격리 재생이다. Prompt feature는 합성이다. Target KV와 Native NIXL은 이 비교에 포함하지 않았다. |
| A2 — 전용 P 실행 | 직접 구현한 EAGLE3 KV writer는 출력 32/32건에 일치했다. 그러나 비교한 Draft KV 12개 배치에 모두 비트 차이가 있었다. Native 쓰기 종료 경로는 같은 관문을 통과했다. | 직접 writer와 정렬 수정의 판정은 HOLD다. 출력 일치만으로 Draft 상태 일치를 주장하지 않는다. |
| A3 — DFlash | P에서 context KV만 쓰는 경로를 실행했다. 최신 vLLM에도 해당 기능이 있다. | DFlash 재현을 새 기여로 계산하지 않는다. |
| B — 역할별 메모리 | 기존 EAGLE3 P와 DV는 Target 및 Draft 상태를 모두 보유했다. DV의 decode-only graph 설정은 graph 캡처 원장을 1.09 GiB에서 0.52 GiB로 줄였다. | 기존 Native 기능이다. 이 값은 전체 HBM 예약량 차이가 아니다. 새 후보는 가중치를 제거하지 않았다. |
| C — 상태 재사용 | 공유 8K prefix에서 APC OFF의 NIXL payload는 1,241,513,984 B였다. Native APC ON은 157,614,080 B였다. | 관측한 payload 차이다. 계측 관문을 통과하지 못한 window다. 지연 개선으로 해석하지 않았다. |
| D — 경계 이동 | 2토큰 연속 실행에서 5/20건의 프로파일 요청이 실제 committed count보다 큰 frontier를 광고했다. 진단은 해당 count를 잘랐다. | 해당 요청의 page 수는 줄지 않았다. 첫 출력을 버퍼링한 경로이므로 서빙 성능으로 비교하지 않았다. |

EAGLE3와 DFlash 모두 P에서 Draft context를 만든다. 두 알고리즘은 Target와 Draft KV를 한 번 전달한다. EAGLE3는 한 층의 autoregressive Draft 경로를 사용한다. DFlash는 별도 context KV 생산 경로를 제공한다. 두 알고리즘에 같은 구현을 적용했다고 주장하지 않는다.

Native 8K의 관측 NIXL payload는 EAGLE3에서 1,241,513,984 B, DFlash에서 1,375,731,712 B였다. 32K에서는 각각 4,966,055,936 B, 5,502,926,848 B였다. 운영 중의 GPU 간 메모리 복사 크기다. 실제 사용자 지연과 같은 값이 아니다.

별도로 검증한 구조적 후보는 import padding, DV graph 저장 공간, page 단위 import, sender lease, committed frontier다. EAGLE3의 첫 DV query는 6행을 스케줄했다. DFlash는 16행이었다. Dual-width graph는 EAGLE3 일부 요청을 1행으로 실행했다. 이 관측을 지속 서빙 개선으로 승격하지 않았다.

8K 근처 EAGLE3 요청 24건에서 입력 길이의 16가지 나머지를 검사했다. 같은 크기의 NIXL payload를 관측했다. 마지막 page 하나의 구조적 상한은 2,424,832 B다. 이는 이 조건에서 관측한 8K payload의 0.196% 미만이다. 해당 host 계측은 E2E 관문을 넘었다. 시간 해석은 진단으로 제한했다.

같은 page 실험의 sender acknowledgement 중앙값은 P 응답 뒤 66.24 ms였다. 이는 source page가 남는 구간이다. 순수 복사 시간이나 제거 가능한 대기 전체로 해석하지 않았다. 빠른 반환은 일반 PD에도 관련되므로 SD 고유 성과로 계산하지 않았다. [후보 원장](../sd_pdv_phase13/CANDIDATE_REGISTRY.md) · [구조 관측](../sd_pdv_phase13/results/structural_phenomena.csv)

## Native KV 쓰기 종료

이 방법은 실제 Draft attention의 KV update를 그대로 호출한다. 별도 수치 경로로 Draft KV를 재구성하지 않는다. 대상은 확인한 TP1 BF16 단일 층 EAGLE3다. Graph capture 크기를 넘는 순수 Prefill batch에서만 적용한다. 다른 batch는 Native로 실행한다.

32K/128의 적격 계측에서 P의 Draft 호출 중앙값은 Native 12.823 ms, K=0 동기화 11.007 ms, 후보 2.746 ms였다. 경로별로 80회 호출을 관측했다. 후보는 Native 대비 78.6%, K=0 대비 75.1% 짧았다. 이 수치는 호출의 시간이다. TTFT, TPOT 또는 E2E 단축률이 아니다.

Native와 후보의 적격 계측은 각각 20건에서 요청당 4,966,055,936 B의 NIXL 복사 1회를 기록했다. 후보는 새 GPU 간 전송을 추가하지 않는다. 메모리 절약은 주장하지 않는다. [호출 시간](../sd_pdv_phase13/results/figures/02_producer_cost.pdf) · [전송 원장](../sd_pdv_phase13/results/handoff_accounting.csv)

별도 CUPTI 계측은 Native와 후보 모두 5% 관문을 넘었다. 관측기의 최대 편차는 각각 5.43%, 8.27%였다. 커널 활성 비중과 timeline은 진단으로만 보존했다. 위 호출 중앙값은 CUPTI window가 아닌, 적격 host/CUDA-event 관측에서 얻었다. [GPU 활성 원장](../sd_pdv_phase13/results/gpu_kernel_activity.csv)

후보는 샘플 12/12개 Draft KV 배치에서 Native와 비트 단위로 일치했다. 배치마다 8,192행을 확인했다. 독립 TP1 Target AR 두 실행은 32/32건에 일치했다. 후보도 32/32건의 전체 greedy token과 종료 사유가 일치했다. Natural EOS 종료 5건을 포함했다. 후보의 기록에서 Draft token을 거절한 round 1,555회를 확인했다.

취소 검사에서는 6토큰을 받은 뒤 연결을 닫았다. 다른 7건이 정상 완료됐다. 재요청의 64토큰도 Target AR과 일치했다. 이 검사는 확률적 샘플링 정합성을 보장하지 않는다. [정합성 영수증](../sd_pdv_phase13/results/correctness_receipts.json)

## 지속 부하 검증

16K 입력과 128토큰 고정 출력을 사용했다. 개발용과 다른 문서 54개를 반복해 조건당 384건을 보냈다. 각 시작에서 동일한 요청 순서와 arrival schedule을 세 구성에 적용했다. 두 번째 시작에서 GPU 쌍을 교대했다. 5개 부하, 3개 구성, 2회 시작에서 30개 코호트와 11,520건을 측정했다. 각 코호트의 arrival window는 191.5초 이상이다. [선택 고정 기록](../sd_pdv_phase13/results/selection_lock.json)

주 기준은 TTFT 2초, TPOT 10 ms/token, 요청별 양의 burst gap p95 100 ms, E2E 9.224초 이내다. 모든 조건을 만족하고 정상 종료한 요청이 90% 이상이어야 한다. 지속 가능 여부에는 별도의 backlog 관문도 적용했다. Goodput의 분모는 첫 예약 도착부터 마지막 요청 종료까지다.

### 1.925 req/s의 독립 재현

| 시작 | 구성 | SLO 충족 | SLO-goodput (req/s) | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 1 | Native P/DV | 98/384 | 0.478 | 5,398 | 6.814 | 6,075 |
| 1 | P의 K=0 동기화 | 124/384 | 0.608 | 4,163 | 6.794 | 4,847 |
| 1 | Native KV 쓰기 종료 | 384/384 | 1.915 | 1,082 | 6.933 | 1,853 |
| 2 | Native P/DV | 99/384 | 0.483 | 5,179 | 6.800 | 5,879 |
| 2 | P의 K=0 동기화 | 152/384 | 0.747 | 3,743 | 6.621 | 4,432 |
| 2 | Native KV 쓰기 종료 | 384/384 | 1.915 | 1,107 | 7.174 | 1,959 |

K=0 기준선은 P에서 제안 샘플링을 생략하지만 Draft forward는 유지한다. DV에서는 세 구성 모두 K5다. 두 기준선의 이 지점 SLO 실패는 모두 TTFT에서 발생했다. 전 구성이 384건을 정상 완료했다.

K=0 대비 goodput 차이는 두 시작에서 각각 +1.306 req/s 및 +1.168 req/s였다. 문서 단위 paired bootstrap 95% CI는 각각 [1.277, 1.333] 및 [1.142, 1.194] req/s다. Native 대비 차이는 +1.437 req/s 및 +1.432 req/s였다. 해당 CI는 [1.411, 1.465] 및 [1.408, 1.459] req/s다. 이는 같은 부하의 차이다. 최대 지속 가능 부하가 같은 비율로 증가했다는 뜻이 아니다. [독립 재현과 paired 분석](../sd_pdv_phase13/results/independent_confirmation.csv)

K=0 대비 후보의 TTFT p95는 두 시작에서 각각 74.0%, 70.4% 낮았다. E2E p95는 61.8%, 55.8% 낮았다. Committed throughput은 1.6%, 1.5% 높았다. TPOT p95는 각각 2.04%, 8.34% 높았다. Native 대비 TPOT p95는 1.74%, 5.50% 높았다. 두 번째 시작은 두 기준선에 대해 5% 회귀 관문을 통과하지 못했다. TPOT의 절대 SLO는 두 시작에서 모두 충족했다.

동일 입력을 짝지었을 때 P HTTP 구간 평균은 K=0 대비 각각 1,658 ms, 1,313 ms 짧았다. DV에 HTTP 요청을 보낸 뒤 첫 토큰까지의 평균 차이는 각각 +4.47 ms, +2.15 ms였다. 구간 차이는 P 측 병목 완화와 일치한다. 이 차이를 커널 단독 효과나 TTFT 백분위의 인과 분해로 해석하지 않는다.

P 대기열의 관측 최댓값은 Native가 9건과 8건, K=0이 6건과 5건, 후보가 두 시작 모두 0건이었다. 각 P 구간에서 100–102회 샘플링했다. DV 대기열의 관측 최댓값은 세 구성 모두 1건이었다. 이 값은 샘플 관측이다. 모든 순간을 연속 계측하지 않았다.

성능 측정은 기본 CUDA Graph 수치 모드를 사용했다. 1.925 req/s에서 후보와 K=0의 전체 출력 일치는 시작별 288/384건 및 296/384건이었다. 후보와 Native의 일치는 285/384건 및 299/384건이었다. 모든 출력 길이는 128토큰이다. 위의 greedy 정합성 관문과 기본 수치 모드의 독립 실행 간 반복성은 다른 검증이다. [출력 반복성](../sd_pdv_phase13/results/fast_mode_output_parity.csv)

같은 구성의 두 시작을 서로 비교해도 완전한 반복성은 없었다. Native는 289/384건, K=0은 293/384건, 후보는 296/384건이 일치했다. K=0과 출력이 같은 요청만 골라도 후보의 TTFT p95 감소 방향은 두 시작에서 같았다. 상대 변화의 문서 단위 95% CI는 각각 [−74.3%, −73.6%], [−70.8%, −69.7%]였다.

### 최대 적격 실측 부하

두 시작에서 주 SLO의 최대 적격 실측 부하는 Native와 K=0이 1.850 req/s, 후보가 1.925 req/s였다. 차이는 +0.075 req/s(+4.05%)다. 기준선의 다음 부적격점은 1.925 req/s였다. 후보의 다음 부적격점은 1.975 req/s였다. 이 지점에서 후보는 backlog 관문을 통과했지만 주 SLO는 143/384건과 107/384건만 충족했다. 완화된 기존 SLO에서는 두 시작 모두 384/384건이 통과했다.

2.0 req/s의 후보는 주 SLO를 79/384건과 68/384건만 충족했다. 후보는 여전히 backlog 관문을 통과했다. Native와 K=0은 두 시작에서 backlog 관문도 통과하지 못했다. 세 구성 모두 이 부하의 주 SLO에서는 부적격이었다.

최대 적격점의 goodput은 Native 1.843/1.843 req/s, K=0 1.839/1.843 req/s, 후보 1.915/1.915 req/s였다. 포화점을 보간하지 않았다. +4.05%는 측정한 부하 지점 기준이다. 15% 이상의 지속 가능 부하 증가는 확인하지 못했다. [QPS 곡선](../sd_pdv_phase13/results/figures/03_heldout_qps.pdf) · [부하와 안정성](../sd_pdv_phase13/results/sustainable_capacity.csv) · [전체 실측](../sd_pdv_phase13/results/heldout_online_serving.csv)

### 병목이 다른 대조

LongBench Natural EOS는 1.9 req/s에서 201.6초 동안 제공했다. Native, K=0, 후보는 각각 383/384건, 384/384건, 384/384건이 주 SLO를 충족했다. Goodput은 각각 1.877, 1.882, 1.881 req/s였다. 모두 232건이 EOS로 끝났다. 후보가 큰 goodput 이득을 낸 조건이 아니다.

1K/512의 4.8 req/s 대조는 79.8초 screening이다. 세 구성 모두 384/384건이 주 SLO를 충족했다. Goodput은 4.697–4.698 req/s였다. 두 대조에서 세 구성의 P 대기열 표본 최댓값은 0건이었다. 대조별 서버 시작은 한 번이다. 이 결과로 지속 가능 최대 부하나 전체 workload의 우위를 주장하지 않는다. [대조 원장](../sd_pdv_phase13/results/workload_controls.csv)

## 신규성과 확장

DFlash의 공식 [Prefill context KV 옵션](https://docs.vllm.ai/en/latest/api/vllm/config/index.html)도 P 단계의 불필요한 Draft 작업을 피한다. [vLLM의 EAGLE3 K=0 샘플 생략](https://github.com/vllm-project/vllm/pull/74054)은 Draft forward를 유지한다. [TensorRT-LLM의 EAGLE3 row 선택](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/models/modeling_speculative.py)은 attention 이후 연산을 필요한 행에만 실행한다. 후보는 EAGLE3의 Native cache update 뒤 attention 읽기부터 생략한다. 이 차이는 이 구현과 이 모델에 한정한다. 일반적인 producer KV 최적화가 새롭다고 주장하지 않는다.

각 P worker에 같은 조건을 적용할 수 있다. DV와 고정 페어를 요구하지 않는다. 실제 확장에서는 기존 historical allocator의 P 서비스 수요를 다시 계측해야 한다. 이번 Phase는 3–8GPU에서 성능을 측정하지 않았다. 다음 단계는 예외 기반 prototype을 명시적 KV-only runner 경로로 교체하는 것이다. 그 뒤 Natural EOS와 혼합 부하에서 독립적으로 검증한다.

논문 후보로는 전용 P가 Draft KV를 쓴 뒤 소비되지 않는 EAGLE3 연산을 생략하는 구조를 남긴다. 가장 중요한 다음 관문은 이 구조의 Prefill 이득을 유지하면서 초과한 TPOT 회귀를 없애는 것이다. 기존 최적화와의 차이는 확인한 소스 경로에 한정한다. 별도 최신 런타임과 3–8GPU의 성능은 미실행이다. [Upstream 비교](../sd_pdv_phase13/UPSTREAM.md) · [설계도](../sd_pdv_phase13/results/figures/01_native_prefix_design.pdf)

## 재현과 보존

Phase XII의 `492963c31809002aab2fe83eb543b30a3b657473`에서 격리 worktree를 시작했다. Target revision은 `b968826d9c46dd6066d109eabc6255188de91218`이다. EAGLE3는 `9629dfce7a4a10564dd48d3e5485c3976095653c`, DFlash는 `9b41424b7109f9c5413454f481b09a82b85333f4c`다. 실행 명령과 소스 체크섬은 원자료와 선택 고정 기록에 있다.

원자료는 `/home/esjung/external/sd-pdv-phase13-20261214/`에 보존했다. 65개 GPU 예약을 종료했다. 명령을 끝낸 56개와 실패한 9개의 로그를 모두 남겼다. 복원 시간을 포함한 예약 합계는 9.666 GPU-hours다. 첫 캠페인 시작부터 GPU 0–7의 새 burner 토큰 확인까지 약 2시간 55분이다. 중단 간격도 포함한다. [GPU 예약 원장](../sd_pdv_phase13/results/gpu_reservations.csv) · [원자료 체크섬](../sd_pdv_phase13/results/artifact_manifest.json)

기존 checkout 13개의 HEAD와 인덱스를 확인했다. TTS-PDV의 `a80c1bba119`, `resume_batch.json`, 중지 상태의 프로세스 3개를 보존했다. 승인된 `/home/esjung/vllm-ep/run_utilize.sh`를 복원했다. GPU 0–7에서 각각 동일 실행의 token counter가 증가했다. [보존 기록](../sd_pdv_phase13/results/preservation.json)
