# Native Feedback-aware PDV PoC

이 디렉터리는 [실험 계약](../reports/pdv_feedback_aware_placement_poc_spec.md)을 실행한다. P, D, V의 모델 Forward에는 Native vLLM을 사용한다. Coordinator는 Open-loop 도착, 검색, RPC, 응답 기록을 담당한다. 별도 Serving Engine은 없다.

## 구성

| 파일 | 역할 |
|---|---|
| `run.py` | CoT, Best-of-N, Beam 및 탐색 대조. Branch와 단계별 부모 간선을 기록한다. |
| `launch.py`, `suite.py` | Native P/D, NIXL, Pooling, 2–8GPU 배치, 케이스별 재시작과 영수증. |
| `native_plugin/` | 34B Llemma 체크포인트용 Native STEP Pooling Head. 원래 LM Head와 Delimiter를 보존한다. |
| `verifiers.py`, `judge.py` | PRM과 ORM의 점수 계약, ThinkPRM의 판정 추출, ProcessBench 비교. |
| `sandbox.py` | LiveCodeBench 표준입출력 평가. 새 User, Mount, PID, IPC, Network Namespace를 사용한다. Capability를 제거하고 실행 시간과 출력을 제한한다. |
| `replay.py` | 고정 입력, 고정 토큰 길이, 고정 V 입력으로 Score→Selection 간선만 바꾼다. |
| `probe.py`, `profile_native.py` | Native 실제 입력 배치와 Clean/Profile/Clean. |
| `optimizer.py` | 제한된 배치 집합에서 Phase Cost와 Feedback Feature를 비교한다. |
| `generator_probe.py` | NIXL 없이 Native Cold Prefill과 Hot-prefix Decode를 각각 계측한다. |
| `dag_sim.py` | 보정 비용과 고정 작업량으로 Feedback 간선 유무의 지연 예측을 비교한다. Live Search 모델은 아니다. |
| `summarize.py`, `paired.py`, `figures.py` | 원자료에서 집계, Paired CI, Figure를 생성한다. |
| `feedback_metrics.py`, `interventions.py`, `verifier_prefix.py` | 완료한 검색 DAG, 고정 작업량 대조, 구조적 Verifier Prefix 재사용 상한. |
| `search_equivalence.py` | 첫 Branch, 전체 생성 경로, 모든 V 입력과 실제 점수의 일치 여부를 각각 비교한다. |
| `concurrency_tails.py` | 34B 배치의 Client 전달 간격을 같은 Worker의 동시 Branch 수에 따라 비교한다. GPU Batch 계측이 아니다. |
| `priority_results.py` | Beam과 Best-of-N을 섞은 동일 Native V Priority 스케줄러의 OFF/ON 비교. |
| `spex_native.py`, `spex_native_matrix.sh` | 공개 SPEX 검색을 Native HTTP에 연결한 별도 대조. |
| `account.py`, `archive.py` | 예약 시간을 계산한다. 파일 해시와 원자료 영수증을 보존한다. |

## 최소 재현

1. CUDA, Native vLLM 및 NIXL 버전을 [환경 영수증](evidence/raw/environment.json)과 대조한다.
2. 승인된 GPU 세 대를 확보한다. 다른 프로세스가 점유한 GPU에서는 실행하지 않는다.
3. 데이터 Revision과 문제 해시를 `evidence/raw/dataset_manifests.json`과 대조한다. `workloads.py --help`로 고정 Split을 재생성한다.
4. 다음 명령에서 `PDV_PY`, `PDV_EXT`, `PDV_G`, `PDV_V`를 각각 Python, 빈 출력 Root, 고정 생성기, 고정 검증기 Snapshot으로 설정한다.

설치 Wheel `vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`의 SHA-256은 `9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b`다. 실제 Wheel의 해시가 설치 영수증과 일치했다. [Upstream Commit](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be)은 Wheel이 보고한 Commit의 전체 SHA다.

Native 실측에는 아래 BF16 모델을 사용했다. `ready.json`의 Snapshot과 `case.json`의 실제 경로를 확인할 수 있다.

| Native 역할 | Hugging Face Repository | Snapshot |
|---|---|---|
| 기본 생성기 | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| MoE 생성기 선별 | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| 큰 Scoring V의 생성기 | `tkitsers/Llemma-metamath-7b` | `c9db76324e6bfb74b5fdd3d893b58a57b8f18074` |
| STEP PRM | `Qwen/Qwen2.5-Math-PRM-7B` | `0610740060112df12585d00a1c5f4624d2f59051` |
| 34B Scoring V | `tkitsers/Llemma-reward-model` | `abea61651ca252a4ad3afbd8ad7fb1b7a12fd057` |
| ORM | `Skywork/Skywork-Reward-V2-Qwen3-8B` | `6f19fdefb933293d4898bdb59a96f7223d998659` |
| 생성형 V | `launch/ThinkPRM-14B` | `1d1b415037cccf826fab6cc1b02c1dac199c0c0f` |

```bash
PDV_MOD=poc_flashvep.pdv_feedback_aware_placement
PDV_SRC=poc_flashvep/pdv_feedback_aware_placement
"$PDV_PY" -B -m unittest "$PDV_MOD.test_contract" -v
"$PDV_PY" -B -m "$PDV_MOD.suite" launch \
  --gpus 0,1,2 --port 25100 --suite "$PDV_SRC/configs/screen3_left.json" \
  --root "$PDV_EXT/screen3_left" --model "$PDV_G" --prm "$PDV_V" \
  --manifests "$PDV_EXT/workloads"
```

완료 파일과 기존 모델 경로를 유지한 채 재개할 때만 실행기에 `--resume`을 추가한다. Profile은 Nsight Systems와 `profile_native.py --help`를 사용한다. Raw Trace의 `settings`, `ready.json`, `case.json`에 실제 명령과 인자가 있다.

GPU를 사용하기 전에 `suite preflight --suite … --model … --prm … --manifests …`로 Live Cohort의 문제 수와 예열 분리를 확인한다. 고정 Replay는 원본 Trace와 재사용할 검색 간선을 별도로 검사해야 한다.

원본 데이터 파일이 있으면 `restore_workloads.py`로 선택 영수증에서 Cohort를 그대로 복원할 수 있다. `--name math500_cal.json`처럼 영수증의 이름을 지정한다. 원본 데이터와 복원 결과의 SHA-256이 모두 맞아야 파일을 생성한다.

비용 모델은 측정 결과가 나온 뒤 다음 순서로 검증한다.

```bash
"$PDV_PY" -B -m "$PDV_MOD.summarize" --root "$PDV_EXT" --out "$PDV_EXT/tables"
"$PDV_PY" -B -m "$PDV_MOD.compare" --runs "$PDV_EXT/tables/runs.json" --out "$PDV_EXT/tables/placements.json"
"$PDV_PY" -B -m "$PDV_MOD.optimizer" --runs "$PDV_EXT/tables/runs.json" --out "$PDV_EXT/tables/optimizer.json"
"$PDV_PY" -B -m "$PDV_MOD.paired" --root "$PDV_EXT" --out "$PDV_EXT/tables/paired_held.json"
"$PDV_PY" -B -m "$PDV_MOD.interventions" --runs "$PDV_EXT/tables/runs.json" --out "$PDV_EXT/tables/interventions.json"
```

같은 도착 Seed를 여러 물리 GPU 집합에서 반복한 경우 `paired.py --gpu-block`을 사용한다. `scale_warm4_*`가 여기에 해당한다. 8GPU의 준비 대조는 `configs/scale_warm8.json`을 사용한다. 측정 전 Worker가 받은 실제 Prompt Counter도 확인한다. `--warm 16`을 설정한 사실만으로 모든 Worker가 준비됐다고 간주하지 않는다.

4GPU의 새 확인은 `scale_confirm4*/*/beam_q065.json.gz`처럼 별도 패턴을 사용한다. 재시작 전에 Client 요청을 받지 못한 기동 실패는 성능 표본이 아니다. `startup_retry.py`는 실패한 케이스만 복구한다. 이전 예열 정책의 결과를 같은 확인 집합에 합치지 않는다.

`export_evidence.sh`는 전체 캠페인의 표, Figure, 원자료 영수증을 새 디렉터리로 내보낸다. `PDV_PLOT_PY`에는 Matplotlib과 NumPy 환경을 지정한다. 진행 중인 서버의 핵심 성능을 확정하는 용도로 사용하지 않는다. `raw_receipts.json`은 큰 Capture와 Profiler SQLite의 해시 및 원본 경로도 남긴다. `published`가 `null`인 파일은 연구 서버에 보존되지만 Git에 넣지 않는다.

## 측정 경계

Client TBT는 각 생성 API Stream 내부의 양의 토큰 전달 간격이다. 검색 단계 사이의 정지는 Feedback 지연에 포함한다. TTFT는 사용자 도착에서 첫 생성 후보 토큰까지다. 최종 답변 시간에는 검증 및 Coordinator 처리를 포함한다. 최종 답변 도착 뒤의 Gold Judge 시간은 제외한다.

대화형 Verified Goodput은 Offered Cohort의 정답, 검증 완료, SLO를 모두 요구한다. Decode 통과율의 분모에는 실패가 포함된다. TPOT/TBT 분위수에는 완료한 요청이 들어간다. GPU 예약, Client RPC, 실제 Kernel 활성 시간은 각각 다른 값이다.

고정 작업 Replay는 원래의 `n>1` 발생을 같은 길이의 개별 생성 호출로 확정한다. 두 Replay Arm은 이 실행 경로를 공유한다. 실제 검색에서 제출한 후보와 점수로 만든 입력을 재사용한다. 미래 점수에 따라 다른 후보를 선택하지 않는다. 따라서 Replay에서 Verified Goodput이나 품질을 주장하지 않는다.

`configs/feedback_replay4_left.json`은 고정 작업량의 4GPU 두 배치를 실행한다. `replay_order.py`로 케이스와 시행 순서를 뒤집는다. 두 물리 GPU 집합에서 같은 입력, 토큰 길이, 도착 일정 및 채점 후보를 사용한다. `--warm-replay-source`는 측정 문제와 겹치지 않는 Trace를 요구한다.

Priority 대조는 `configs/think_priority4_left.json`을 사용한다. 같은 Native 스케줄러에서 `--v-feedback-priority`만 바꾼다. 각 Arm에 `--v-salt`를 적용한다. 사례마다 동일한 V Cache 범위를 유지하되, 같은 입력을 다시 실행하는 다음 Arm이 그 Cache를 재사용하지 않는다. 임계값은 제출 제어다. GPU Kernel을 즉시 선점한다고 가정하지 않는다.

ThinkPRM 고정 Replay에는 두 호출을 모두 기록한 Live Search 원본을 사용한다. Critique의 후보별 출력 길이와 Verdict의 실제 입력 Token IDs를 고정한다. Native에서 두 Forward를 다시 실행한다. 입력과 출력 길이의 해시는 비교에 포함한다. 실제 Score가 바뀌어도 Replay에서 다음 후보를 바꾸지 않는다. 배치 효율이나 Cache 적중까지 고정되는 실험은 아니다.

`configs/feedback_think_mechanism4_left.json`은 같은 ThinkPRM 입력으로 세 의존성 대조를 실행한다. `g-overlap-only`에서는 생성에 대한 Score 간선을 없애되 한 요청 안의 검증 RPC는 직렬로 실행한다. `configs/feedback_density4_left.json`은 Scoring PRM의 일부 차단 간선만 제거한다. 두 대조는 `interventions.py`에 기록한다.

가변·Diverse·Dynamic Branching 정책은 해당 형태를 검토하는 Native 대조다. 원본 FastTTS 구현을 복제한 것이 아니다. 34B Verifier의 실행 정합성과 Verifier 품질을 구분한다. Coding 결과는 공개 STDIN 테스트 결과다. 숨겨진 공식 LiveCodeBench 점수는 아니다.

`configs/llama_deploy_left.json`과 `configs/llama_deploy_right.json`은 34B Scoring V의 4GPU 비교다. 각 V는 2 GiB의 KV 예산과 Eager 모델 실행을 사용한다. 생성기는 동일 Native 설정을 유지한다. 배치와 세 부하의 순서를 물리 GPU 집합별로 교차한다. 원래 Llemma Snapshot과 평가된 Delimiter를 사용한다.

최초 34B 설정은 보존했다. `configs/llama_deploy_retry_left.json`은 비어 있던 예열 Split만 바꾼다. `replay_order.py`가 반대 배치 및 Arm 순서를 만든다. 최초 서버는 기동했으나 해당 Client는 실제 요청을 보내지 않았다.

`configs/llama_matchedkv4_{left,right}.json`은 34B V의 총 KV 예산을 4 GiB로 고정한다. G3/V1의 V는 4 GiB를 쓴다. G2/V2의 각 V는 2 GiB를 쓴다. 독립된 MATH-500의 128개 문제에서 폭 2와 폭 4를 따로 비교한다. V Weight 복제와 Generator 수는 달라진다. 같은 KV 예산을 사용해도 전체 HBM 사용량은 같지 않다.

`configs/scale_invariant4_{left,right}.json`은 4GPU 두 배치에 모두 Native Batch Invariance를 적용한다. 앞선 기본 모드와 같은 성능군으로 합치지 않는다. `search_equivalence.py`로 첫 후보, 최종 텍스트 및 같은 입력의 V 점수를 비교한다. `paired.py --gpu-block`은 부하별 독립 Native 시작을 짝지어 분석한다.

`bi_path_matrix.sh`는 3GPU 및 4GPU에서 관측한 첫 추론 단계의 입력을 고정한다. 단일 Native 생성기에 n=2로 보낸다. V와 NIXL을 사용하지 않는다. GPU별로 기본 실행과 Eager 순서를 교차한다. 같은 입력으로 제출 폭 1과 8의 전체 토큰 및 종료 이유를 비교한다. 이는 별도 `CORRECTNESS_ONLY` 진단이다. 실제 검색의 성능 비교나 커널 수준 원인 규명이 아니다.

`configs/think_verdict4_left.json`은 Critique의 우선순위를 그대로 두고 차단된 한 토큰 Verdict만 우선 제출한다. 같은 V에서 한 번에 하나의 최대 4개 Sequence 그룹만 우선한다. 일반 그룹이 완료되기 전에는 다시 우선하지 않는다. Native Scheduler 수준의 우선 요청이다. GPU Kernel을 선점하거나 모든 오래된 요청의 기한을 보장하지 않는다.
