# PV/D Embedding Replication — 독립 PoC

판정은 `ALREADY_REPLICATED_LOCAL_EMBEDDING`이다. Qwen3-8B의 기존 Graph PV/D에서는 EAGLE3 K5와 DFlash K15 모두 Draft GPU에서 임베딩을 조회했다. 두 GPU의 임베딩 weight는 비트 단위로 일치했다. 별도의 복제 경로는 구현하지 않았다. Native P/DV 대비 성능 역전은 미측정이다.

## 배치와 정합성

GPU 0은 Target Prefill과 Verification을 실행했다. GPU 1은 Draft를 실행했다. 두 모델 모두 BF16, vLLM `0.32.0+cu129` V2, PyTorch `2.13.0+cu129`, CUDA Graph ON, Chunked Prefill ON, APC OFF, batch token budget 8192를 사용했다. Phase XII의 모델 revision을 유지했다.

| 모델 | PV GPU 0 | Draft GPU 1 | 관측된 weight 크기 |
|---|---|---|---|
| EAGLE3 K5 | Target embedding 및 Target LM head | Target과 동일한 embedding, 독립 Draft LM head | 각 embedding 1,244,659,712 B, Draft head 262,144,000 B |
| DFlash K15 | Target embedding 및 Target LM head | Target과 동일한 embedding 및 LM head | 각 embedding 및 LM head 1,244,659,712 B |

두 embedding의 shape는 `[151936, 4096]`이다. 각각 1.159 GiB다. 각 token vector는 8,192 B였다. EAGLE3 체크포인트에 별도 input embedding이 없었다. 32,000행 LM head와 `d2t` 매핑은 있었다. DFlash 체크포인트에는 별도 input embedding과 LM head가 없었다. 어느 경우에도 embedding이나 vocabulary 매핑을 바꾸지 않았다.

Native vLLM의 공유 함수는 같은 장치에서 Target 모듈을 Draft에 연결할 수 있다. 기존 Graph PV/D는 먼저 GPU 1에 복사본을 만든다. 그런 다음 공유 함수에 GPU 1의 모듈을 제공한다. GPU 0의 파라미터를 참조하는 것과 다르다. 두 실행에서 초기 loader가 embedding과 head를 합쳐 2,489,319,424 B를 복사했다고 기록했다. EAGLE3가 최종적으로 보유한 LM head는 체크포인트의 독립 head다. 초기 복사량을 지속적인 메모리 사용량이나 요청당 전송량으로 계산하지 않았다. [Native 공유 함수](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/eagle/utils.py) · [Native DFlash loader](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/dflash/utils.py)

GPU에서 읽은 파라미터의 SHA-256을 비교했다. 대표 9개 token ID의 lookup 결과는 양쪽 weight의 해당 행과 모두 일치했다. CUDA trace에서 GPU 1의 독립 lookup kernel을 확인했다. 실제 최초 제안과 반복 제안에서도 GPU 1의 EAGLE3 lookup과 DFlash의 embedding–RMSNorm 융합 kernel을 확인했다. Kernel 이름이 같은 관측을 전체 lookup 횟수로 계산하지 않았다. Graph 캡처 수도 별도로 기록했다.

[Graph PV/D 소스](../sd_pdv_phase2/placement.py) · [Weight 배치](../pvd_embedding_replication_poc/results/embedding_placement.csv) · [Kernel 관측](../pvd_embedding_replication_poc/results/embedding_weight_audit.json) · [메모리 원장](../pvd_embedding_replication_poc/results/memory_breakdown.csv) · [배치 그림](../pvd_embedding_replication_poc/results/figures/02_resident_weights.pdf)

별도 CUDA Graph, batch-invariant greedy 검사에서 TP1 Target AR과 전체 token ID를 비교했다. 두 PV/D 모델 모두 1K 입력·64 token 고정 출력에서 6/8건, LongBench·최대 64 token에서 7/8건이 일치했다. 각 모델에서 종료 사유는 16/16건이 일치했다. Natural EOS 종료 사례 4건의 전체 출력도 일치했다. 두 PV/D 모델의 출력끼리는 16/16건이 일치했다. AR과의 불일치 원인은 분리하지 않았다. 전체 출력 정합성은 두 모델 모두 `HOLD_RUNTIME_OR_CORRECTNESS`다. 이 판정은 임베딩 weight와 lookup의 정합성 판정과 별개다.

[정합성 영수증](../pvd_embedding_replication_poc/results/correctness_receipts.json)

## 관측한 전송과 제외한 비교

아래 값은 1K/512, 8K/512, 16K/128의 기능 확인과 워밍업에 포함된 제안 호출의 합이다. Offered QPS는 각각 4.0, 0.85, 0.65였다. 두 모델 모두 각 조건에서 6/6건을 완료했다. 패킷을 만들고 복사하는 경로에서 필드를 기록했다. Chunked Prefill과 혼합 batch는 최초·반복 전송과 구분했다.

| 모델 | 제안 호출 | Target hidden feature | D→V proposal ID | Embedding vector |
|---|---:|---:|---:|---:|
| EAGLE3 K5 | 1,588 | 6,165,381,120 B | 136,000 B | 0 B |
| DFlash K15 | 1,560 | 10,987,479,040 B | 290,040 B | 0 B |

관측한 제안 경로에는 원격 embedding lookup이 없었다. Embedding vector 복사 호출도 0회였다. 추가 복제로 제거할 전송량과 호출 수는 각각 0 B와 0회다. 이 판정은 기존 replica를 한 번 더 만들 필요가 없다는 뜻이다. 필요한 추가 HBM은 0 B다. 불필요하게 두 번째 복사본을 만들면 GPU 1에 embedding weight 1,244,659,712 B가 더 필요하지만, 이 복사본은 만들지 않았다.

전체 D/V 경계의 시간, 순수 DMA 시간, 임베딩 관련 노출 지연 및 경계 내 비중은 `UNMEASURED`다. 제거할 전송이 없으므로 Original/Replicated 비교와 인위적인 Remote/Local microbenchmark는 `NOT_RUN`이다. TTFT·TPOT·E2E·goodput 변화 및 Native P/DV 대비 순위도 미측정이다. Target hidden feature, 제안 ID, D/V 실행 의존성은 그대로 남는다. 이 측정은 남은 비용의 인과적 비중을 보여주지 않는다. 이 PoC는 기존 P/DV 동기를 뒤집는 증거를 제공하지 않는다. [Phase V](sd_pdv_phase5_runtime_equalization_and_strong_baseline_summary.md) · [Phase VI](sd_pdv_phase6_causal_motivation_and_dv_locality_summary.md) · [Phase VIII](sd_pdv_phase8_multifactor_dv_overhead_amplification_summary.md) · [Phase XI](sd_pdv_phase11_capacity_oriented_heterogeneous_worker_allocation_summary.md)

[전송 원장](../pvd_embedding_replication_poc/results/communication_breakdown.csv) · [전송 그림](../pvd_embedding_replication_poc/results/figures/03_proposal_payloads.pdf) · [중단 관문](../pvd_embedding_replication_poc/results/gate_decision.json)

## 보존과 재현

별도 worktree와 원자료 디렉터리를 사용했다. Phase XIII의 GPU 예약, 프로세스, 코드와 원자료에는 변경을 가하지 않았다. 해당 Phase의 기존 작업이 GPU 0–1을 반환한 뒤에만 두 GPU를 빌렸다. 두 배치 확인과 한 정합성 검사로 총 0.353 GPU-hours를 예약했다. 시작 원장 등록부터 최종 GPU 반환까지 약 12분 24초였다. 마지막 예약을 반환할 때 GPU 0–1에 승인된 burner를 복원했다. TTS-PDV checkpoint `a80c1bba119`, 재개 파일, 중지 프로세스를 기존 상태와 대조했다.

원자료는 `/home/esjung/external/pvd-embedding-replication-20261214/`에 있다. 실행 명령, weight hash, CUDA trace, 패킷 필드, 포인터는 원자료에서 확인할 수 있다. Git에는 원문 prompt, 전체 출력 token, 포인터를 포함하지 않는다. [GPU 예약 원장](../pvd_embedding_replication_poc/results/operations/gpu_reservations.csv) · [증거 매니페스트](../pvd_embedding_replication_poc/results/artifact_manifest.json)
