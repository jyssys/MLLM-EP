# Direction C · Attention–Expert pipeline 물리 비교

**`NO_GO_INCREMENTAL`**. 실제 H200에서 독립 Request 사이의 Attention·Expert 중첩과 Peer 왕복을 확인했다. Pipeline은 같은 원격 배치의 직렬 실행보다 paired median 28.75–45.50% 빨랐다. 동일 두 GPU의 DP2를 기준으로 삼으면 최고 개선이 0.82%였고, 8개 조건 중 7개는 느렸다. 원래 Native Decode와 함께 실행하는 Online 통합은 `NOT_RUN`이다. [물리 원시 요약](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.json)

Qwen3-30B-A3B BF16의 원본 Decoder Layer에서 Attention과 Sparse FFN의 실행 경계를 사용했다. 같은 GPU에 유지되는 Prompt KV와 Residual은 각 요청의 causal 순서를 따른다. 원격 Expert는 Attention에서 준비한 Normalized Activation을 받아 원본 Router와 Expert Weight로 계산하고 결과를 다시 보낸다. 서로 다른 요청을 미세 배치로 나누면 한 요청의 Expert 작업과 다른 요청의 Attention을 겹칠 수 있다. 이 구조의 가장 가까운 기존 방식은 MegaScale-Infer의 ping-pong AFD다. 가설은 이 환경에서 실제 P→D→P 이동을 포함해 Prefill 지연을 낮출 수 있는지다. [고정 모델 Config](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) · [Qwen3 MoE Decoder Source](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/model_executor/models/qwen3_moe.py) · [MegaScale-Infer](https://arxiv.org/abs/2504.02263)

| Arm | GPU 배치와 실행 |
|---|---|
| C0 Native Large | 하나의 GPU에서 전체 독립 Request를 원래 Attention과 Expert Kernel로 한번에 처리 |
| C0 Native Matched | 하나의 GPU에서 C2/C3과 같은 두 개 또는 네 개의 독립 Request 묶음을 처리 |
| C0 DP2 Matched | 원본 가중치가 있는 두 GPU에 동일한 묶음을 분배하고 각각 전체 Decoder Layer를 실행 |
| C1 Serial Offload | Attention GPU와 Expert GPU 사이의 실제 왕복을 유지하고 이전 묶음의 반환까지 다음 Attention을 대기 |
| C2/C3 Pipeline | 2/4개 독립 묶음에서 각 요청의 반환만 다음 Layer를 차단하며 다른 묶음이 계속 진행 |

설치된 vLLM의 fused RMSNorm·RoPE, FA3, fused top-k와 BF16 grouped Expert Kernel을 사용한다. 원본 LongBench 기반 Qwen3 Token ID와 SHA를 검증하고 독립 Source를 사용한다. Cached-prefix 형상은 같은 입력의 앞쪽 원본 Token 전체를 각 선택 Layer에서 계산해 실제 K/V를 생성한다. 출력 Hidden+Residual과 각 Layer의 K/V를 arm 간 비교한다. Layer 일부의 물리 replay에는 online paged scheduler와 별도 active Decode가 없다. EP2 online 기준선은 이전의 실제 `--data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel --expert-placement-strategy linear --all2all-backend allgather_reducescatter` 경로가 담당한다. C의 Expert GPU 하나가 모델의 128 Experts를 그대로 처리하는 경우는 EP2로 분류하지 않는다. [물리 코드](../moe_pd_prefill_heavy_idle_compute_discovery/attention_expert_pipeline.py) · [Native EP2 launcher](../pd_resource_complementary_parallelism/moe_ep_native.py) · [vLLM EP 설치 계약](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)

## 통신 및 차별화 한계

`ANALYTICAL_BOUND`. 원격 경계의 BF16 Activation은 한 방향에 token·layer당 `2,048 × 2 = 4,096 B`다. 선택한 Layer마다 왕복하면 `8 KiB`이고, 48개 Layer 전체 원격 실행은 `384 KiB/token`이다. 기존 Native KV Handoff의 `96 KiB/token` 대비 4배다. 8,192개 Query 행에서는 48개 Layer 왕복 payload가 3 GiB다. 이 수치는 원격 전송의 논리 Tensor payload이고 순수 NVLink 링크 지속 시간, ACK, Event 동기화 및 CPU 발행 비용은 실측 영역이다. [기존 Native EP2 물리 KV](pd_moe_resource_sharing_discovery.md)

ExpertPlex는 별도 Prefill/Decode 단계 사이에서 Expert를 함께 사용하며 Tile Scheduling과 Decode 보호를 포함한다. 이 PoC의 독립 Attention–Expert 이동에는 Prefill phase의 idle 사용을 주장하기 위한 Decode 동시 실행·격리가 추가로 필요하다. 기존 자체 MoE 커널 중첩 실험도 active Decode의 Attention과 Prefill Expert Compute가 경합한다는 사실을 확인했다. 실제 원격 pipeline과 동일 자원 Native DP2 비교를 기준으로 물리 후보를 선택한다. [ExpertPlex](https://arxiv.org/html/2607.18002v1) · [기존 active Decode 중첩](pd_moe_resource_sharing_discovery.md)

첫 물리 epoch는 DP2의 두 번째 GPU에서 Triton dispatcher가 잘못된 current CUDA device를 참조해 timing 전 종료했다. 개별 replica 및 양쪽 Peer stream에 device scope를 적용한 별도 epoch를 사용했다. Epoch 안에서 geometry별 실행을 분리해, 한 geometry의 timeout이나 오류가 다른 geometry의 증거를 지우지 않도록 했다.

## 실측 결과

`MEASURED_PHYSICAL`. GPU 5/6의 같은 두 H200에서 2층 Smoke와, LongBench 자연 길이 cohort의 원래 Qwen3 chat 토큰을 사용한 연속 4층 시험을 완료했다. 각 Main shape는 서로 다른 문서 4개를 함께 실행했고 Arm당 warmup 2회와 측정 12회를 사용했다. 같은 경우 안에서 Arm 순서를 반복마다 순환했다. 두 미세 배치에서는 Request 2개씩, 네 미세 배치에서는 Request 1개씩 처리했다. Query 행을 같은 요청 안에서 분할하지 않았다. Cached 조건의 4,096개 위치는 정확한 앞부분에서 생성한 원래 K/V다. 실제 Native B16384의 16K 중심 형상은 한 iteration에 Request 하나인 16,384-Query였다. 아래 행은 동일 총 Query budget을 여러 독립 Request에 분배하는 물리 Counterfactual이다. 2×16K 전체 Request의 동시 실행은 `NOT_RUN`이다. [Native 운영 측정](moe_pd_prefill_heavy_idle_compute_poc_spec.md) · [고정 입력 및 결과 메타데이터](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.json)

| 전체 Query / 요청당 Cached KV | Native Large | Local micro2 / micro4 | DP2 최선 | Serial peer2 / peer4 | Pipeline2 / Pipeline4 |
|---|---:|---:|---:|---:|---:|
| 8,192 / 0 | 9.963 | 10.897 / 13.050 | 7.047 | 11.788 / 14.110 | 7.356 / 10.128 |
| 16,384 / 0 | 20.440 | 21.848 / 23.338 | 12.173 | 23.286 / 25.239 | 13.183 / 14.087 |
| 8,192 / 4,096 | 13.005 | 14.032 / 16.150 | 8.647 | 14.916 / 17.044 | 8.596 / 10.772 |
| 16,384 / 4,096 | 26.589 | 28.946 / 29.827 | 15.260 | 30.185 / 31.630 | 17.766 / 17.205 |

수치는 네 Layer를 실행한 wall time p50의 ms다. DP2 최선은 네 경우 모두 DP2 micro2였다. 8,192-Query Cached 조건에서 Pipeline2는 12쌍 중 10쌍에서 DP2보다 빨랐고, paired median 절약률은 0.82%, 각 팔의 p50 차이는 0.051ms였다. 나머지 조건의 최선 Pipeline도 DP2 대비 paired 결과가 각각 −4.72%, −8.23%, −12.86%였다. 이 차이는 전체 Prefill의 10–15% 물리 승격 목표를 충족하지 못했다. [모든 Paired Arm의 원시 표본](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.json)

![동일 GPU 예산의 Attention–Expert pipeline 비교](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.svg)

`CORRECTNESS_ONLY`. 네 Main shape의 모든 비교 Arm에서 전체 Hidden+Residual과 네 Layer의 Key 및 Value가 각각 matched Native와 BF16 bitwise 일치했다. Native Large 및 Native micro2/4 비교도 모두 bitwise 일치했다. Smoke의 두 선택 Layer 역시 같은 검사를 통과했다. 실제 전체 Checkpoint의 Logit 및 생성 품질은 검사 대상에 포함되지 않았다. [정합성 텐서 요약](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.json)

`DIAGNOSTIC`. 총 8,192 Query에서 micro4 CUDA trace의 A/X Kernel 교집합은 직렬 0.000ms, Pipeline 3.458ms였다. Pipeline은 양쪽에서 각각 16개, 방향당 128 MiB의 `Memcpy PtoP (Device -> Device)`를 기록했다. 방향별 Copy 구간 합집합은 A→X 0.375ms, X→A 0.390ms였다. 직렬 대조는 동일한 횟수와 바이트를 이동했다. Trace의 wall time은 clean p50 대비 Serial4 +13.02%, Pipeline4 +47.93%였으므로 이 절대 커널·복사 시간은 5% observer 기준 밖이다. Clean makespan 자체에는 Peer 이동, launch와 dependency wait를 포함했다. [Trace 파생값과 SHA](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.json) · [원시 CUPTI 및 정확한 측정 코드](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/raw_pipeline.tar.gz)

한 Request가 실제 Native 16K batch 전체를 차지하는 구간은 여러 독립 Request가 필요한 현재 pipeline의 투입 기회를 줄인다. 두 16K Request를 함께 모으는 추가 실험에도 별도 admission 및 Decode 보호가 필요하다. 낮은 물리 순이익과 기존 AFD와의 구조 중복 때문에 현재 후보는 Online으로 승격하지 않았다.

## 재현

아래 명령은 워크트리 루트에서 승인된 두 GPU lease 안에 실행한다. 각 geometry를 새 프로세스로 같은 방식으로 재현할 수 있다. 실제 실험의 절대 경로, UUID, runtime 소스 및 GPU 상태는 Archive 안의 환경·원시 파일로 확인했다. [원시 증거 SHA](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/manifest.json)

```bash
runtime=/path/to/mllm_epd_runtime_env
model=/path/to/qwen3-30b-a3b
workload=/path/to/frozen/longx16-n24.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
"$runtime/bin/python" -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.attention_expert_pipeline \
  --model "$model" --workload "$workload" --out /path/to/results \
  --geometry 4x2048x0 4x4096x0 4x2048x4096 4x4096x4096 \
  --layers 4 --samples 12 --warmup 2 --profile
python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.attention_expert_figure \
  --raw /path/to/results/attention_expert_pipeline.json --out /path/to/figure.svg
```
