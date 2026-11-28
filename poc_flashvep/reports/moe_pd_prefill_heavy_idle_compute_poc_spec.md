# MoE Prefill-heavy PD 실험 계약

Qwen/Qwen3-30B-A3B 원본 BF16을 H200의 실제 PD 및 aggregated runtime에서 평가한다. 패키지 기준 Branch는 `5bdd6ef5e91840e37c776c2ad937866531e6a391`이다. 고정 모델 snapshot은 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`이며, 공식 모델은 attention head 32, KV head 4, head width 128, hidden width 2,048, 48개 MoE layer, 128개 Routed Expert, top-8, Expert FFN width 768인 구조다. 현재 config의 position 상한은 40,960이고, 주 실험의 prompt와 출력은 원래 32,768 token 계약 안에서 선택했다. [고정 모델](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39)

1P/1D에 GPU5/6을 사용하며 두 GPU는 NV18 연결과 NUMA 1을 공유한다. Runtime은 vLLM 0.26.0+cu129, PyTorch 2.11.0+cu129, Transformers 5.16.1, Driver 580.126.16, NIXL 1.4.1, NCCL 2.28.9다. P/D 각각 모델 전부를 상주시킨 뒤 NIXL로 실제 KV를 옮긴다. 주 측정은 unquantized Triton Fused MoE, FlashAttention 3, CUDA Graph, chunked prefill, APC Off, non-thinking 및 greedy 계약을 쓴다. 표준 대조에서 P/D KV budget은 48 GiB다. Agg DP2/EP2 및 TP2의 실용 KV budget과 동일 용량 대조는 각각 기록한다. 선택적 DeepEP HT 대조는 기존 DeepEP 1.2.1 `73b6ea4a439ba03a695563f9fd242c8e4b02b37c` build를 사용했다. 런타임의 HT Backend가 CUDA Graph를 비활성화했다. [기존 DeepEP build](pd_moe_resource_sharing_discovery.md)

## Workload와 증거

원본 LongBench QA 입력을 Qwen3의 실제 non-thinking chat template로 다시 토큰화한다. Verbatim 요청은 prompt 본문을 유지한다. 길이 제어용 4/8/16/24/32K trace는 원본 코퍼스의 다음 문서를 빌려 모자란 부분을 채운다. 문서가 연장된 횟수와 동일 token stream을 별도로 세고, 이 구간의 모델 출력은 실제 task score와 구분한다. 마지막 고정 prompt 후보는 출력 16과 합쳐 32,768을 만족하는 32,752다. 사용자에게 보내는 고정 출력 길이는 모두 16 이상이다. P-only 용량 probe와 KV 준비 과정의 버린 한 토큰은 내부 Stage 계측에 한정한다. [원본 prompt lineage](pd_prefill_heavy_resource_motivation.md) · [새 trace builder](../moe_pd_prefill_heavy_idle_compute_discovery/prepare.py)

P-only의 실제 포화 측정으로 QPS를 정한다. 가장 높은 완료율의 budget에서 60–125%를 탐색하고, 주 입력은 더 긴 독립 cohort로 확인한다. 도착은 seed 기반 open-loop이며, drain 성능과 안정된 서비스 용량을 별도로 본다. P와 D의 실제 커널 범위 및 NVML GPM을 같은 중앙 구간으로 제한한다. Nsight/CUPTI 계측은 앞뒤 clean 대조와 각각 같은 trace를 쓰고 5% 기준을 유지한다. CUPTI가 copy를 수집하지 않은 epoch의 kernel-idle과 proxy 요청이 비는 구간은 별도 증거다. 다음 Native KV 도착을 알고 있는 사후 분석은 `OFFLINE_ORACLE`이다.

## 고정 기준

- Motivation은 P Kernel Busy ≥80%, P 독립 Reference 대비 ≥85%, P backlog, D Kernel Busy ≤30% 탐색 범위 및 5% Observer Guard를 사용한다. Compute-ready는 P scheduler와 admission 계측으로 해석한다.
- Physical 후보는 원래 route와 Expert assignment 보존, 통신 포함 MoE와 Prefill 경로 유효 이득, 실제 Decode 경계와 원본 BF16 정합성을 먼저 확보한다. 우선 목표는 전체 Prefill 10–15% 가능성이다.
- Online 승격은 NativeStrong 대비 TTFT p95 ≥15% 감소, TPOT p95와 ITL p99 각각 +5% 이하, 절대 Decode 통과 ≥95% 및 Native 비열등, original-model 품질 비열등과 동일 GPU 수다. 사전 절대 SLO는 TTFT 5,000 ms, TPOT 33 ms 및 각 ITL 34 ms다.
- 실제 적격 후보만 Router 이후 hard assignment를 λ에 맞춰 일부 P/D에 배치한다. 후보 A는 원본 Expert가 받은 모든 행을 한 위치에서 실행한다. 후보 B는 동일 Expert 내부 행을 양쪽에 배치한다. 후보 C는 독립된 요청을 Attention–Expert 순서로 이송한다. 추가 모델 가중치, 라우팅 수정, 기존 KV의 다른 배치, shared expert 분리는 실험 방법에서 제외한다.
- 실험 자원은 기존 소유자와 `train_lm.py` identity를 검증한 뒤 lease로 사용한다. 순서대로 실행해 격리한다. 단일 epoch의 성능 결과에서 다른 연구 GPU 작업의 간섭을 확인하지 못한 경우 그 범위를 표시한다.

## 재현

아래 명령의 작업 디렉터리는 실험 worktree 루트다. `prepare`는 고정 원본 자료의 SHA와 tokenizer에서 다시 토큰화한 입력을 외부 `frozen` 공간에 기록한다. GPU batch에서는 원래 실험과 같은 H200 UUID를 검증하는 기존 `gpu_epoch`를 사용하며, catalog에 포함된 env 및 frozen plan이 실제 동작 원본이다. 원본 LongBench 본문과 모델 shard는 별도 로컬 자산으로 보존했다.

```bash
runtime=../mllm_epd_runtime_env
old=../h200_resource_pd_runs
runs=../h200_moe_idle_runs
pkg=poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery
"$runtime/bin/python" -m "$pkg.prepare" --source ../h200_eada_runs/longbench/qwen_128.json \
  --model "$old/models/qwen3-30b-a3b" --out "$runs/frozen-replay"
"$runtime/bin/python" -m "$pkg.plan" --root "$runs" \
  --prefill pcal-b8192 pcal-b16384 --out "$runs/plan-replay.json"
"$runtime/bin/python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
  --run-dir "$runs/pd-replay" --devices 5,6 --wall-seconds 900 -- \
  "$runtime/bin/python" -m "$pkg.study" --layout pd --layout-audit \
  --model "$old/models/qwen3-30b-a3b" --out "$runs/pd-replay/online" \
  --batch-tokens 16384 --d-batch-tokens 8192 --cache-gib 48 \
  --activity-library "$old/libpd_kernel_activity.so" \
  --case "light_16k:$runs/frozen/16384x16-n64.json:3.215" --profile light_16k
```

N128의 선택적 D READ 계측은 이전 H200 P/D에서 검증한 원래 소스를 그대로 읽는다. `--nixl-observer-source`에 입력한 소스의 SHA-256은 `b30e830a386e309367b97c6db8d29278c4fe50e38f3cf165996298269745e4ca`다. 별도 출처 worktree의 `git show d76e9785e0928811051c9fd8dd32bf5c7497df5b:poc_flashvep/mllm_epd_prefill_heavy_modality_discovery/nixl_ready.py`로 복구할 수 있다. Clean/Profile/Clean은 5% 경계를 함께 적용했다. 동일 자원 기준선은 `run_baselines.sh`와 동결된 plan으로 반복할 수 있다. [측정용 launcher](../moe_pd_prefill_heavy_idle_compute_discovery/study.py) · [기준선 launcher](../moe_pd_prefill_heavy_idle_compute_discovery/run_baselines.sh)

저장한 원자료에서 GPU 없이 33개 online 비교 행, 실제 EP2 weight mapping 및 그림을 다시 생성할 수 있다. `baselines --figures`와 `motivation` 그림은 Matplotlib을 사용한다.

```bash
evidence=poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results
replay=$(mktemp -d)
tar -xzf "$evidence/raw_native_probes.tar.gz" -C "$replay"
tar -xzf "$evidence/raw_native_baselines.tar.gz" -C "$replay"
python -m "$pkg.baselines" --raw-root "$replay" --out "$replay/reduced-baselines" --figures
python -m "$pkg.motivation" --raw-root "$replay" --out "$replay/reduced-motivation"
```
