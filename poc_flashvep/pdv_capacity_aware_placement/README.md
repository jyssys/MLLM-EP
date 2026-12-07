# Verification Capacity-aware Hybrid PDV

이 구현은 Native vLLM의 실행 코드를 바꾸지 않는다.
기존 Native Scheduler, NIXL, Reward/Pooling, 생성 Server 및 Search Controller를 사용한다.
새 코드는 배치별 보정, 수요 예측, 배치 추천 및 같은 Trace의 온라인 검증을 담당한다.
[실험 계약](../reports/pdv_capacity_aware_placement_method_poc_spec.md)에 목적과 판정 기준을 기록했다.

## 결과를 확인하는 순서

1. [최종 보고서](../reports/pdv_capacity_aware_placement_final_summary.md)에서 실측 결과와 판정을 확인한다.
2. [Core Figure 목록](figures/core/figure_manifest.json)과 [Broad Figure 목록](figures/broad/figure_manifest.json)에서 Figure별 근거와 한계를 확인한다.
3. [배치 선택기 Viewer](figures/pdv_placement_optimizer_interactive.html)를 로컬 브라우저에서 연다. 네트워크가 필요하지 않다.
4. [원본 증거 목록](artifacts/raw_receipts.json)에서 로그, Search Trace 및 판단 Receipt의 SHA-256을 찾는다.

Core와 Broad는 다른 시점에 봉인한 예측이다. 두 평가의 Regret을 합산하지 않는다.
4GPU 독립 확인 실행은 사전 지정한 세 배치만 비교한다. Core의 전체 후보 평가에 더하지 않는다.

## 실행 경계

1. `plans.py` 및 `matrix.py`는 동일 요청과 Native 구성을 생성한다.
2. `phase_probe.py`는 단독 Wave와 동일 상주의 혼합 부하를 측정한다.
3. `measure.py`는 원본 요청, Search DAG 및 Native Counter를 집계한다.
4. `workflow.py`는 보정과 개발 검증을 나눈다. 검증된 Feature 집합을 저장한다.
5. `protocol.py`는 별도 Replay를 먼저 등록한다. Native 실행 뒤 추천과 비교 Arm을 고정한다.
6. `launch_frozen.py`는 선택한 Arm과 그 대조를 Native vLLM에 배포한다.
7. `evaluate.py`는 고정된 결정과 실제 응답을 비교한다.
8. `figures.py`와 `viewer.py`는 실측, 예측 및 개념을 구분한다.
9. `budget.py`는 전체 예약 비용과 정책별 Replay 비용을 구분한다.

Native Loader와 Client는 `pdv_dense_motivation`의 고정 실행 경로를 사용한다.
기존 소스와 기존 Raw 결과는 수정하지 않는다.
새 Runtime Patch는 필요하지 않았다.
Qwen과 PRM이 다른 모델인 경우 Generator의 KV를 V에서 사용하지 않는다.
M4의 Native 예약 비율 0.47은 시작 설정이다.
같은 M4 배치에서 Weight와 명시적인 KV Byte는 바꾸지 않는다.

## 재현 흐름

다음 예시는 Campaign 경로를 사용한다.
실제 환경과 모델 Revision은 `environment.json`에 있다.
각 GPU Scope의 명령과 버전은 보존된 `jobs` 및 `leases` Receipt에서 확인한다.

```bash
export PDVC_MOD=poc_flashvep.pdv_capacity_aware_placement
export PDVC_RAW=/home/esjung/external/pdv-capacity-aware-20261206
export PDVC_PY=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python

"$PDVC_PY" -B -m "$PDVC_MOD".measure --root "$PDVC_RAW" \
  --include '*_cal_*' --include '*_dev_*' --include '*_tune_*' \
  --out "$PDVC_RAW"/review/calibration_for_fit

"$PDVC_PY" -B -m "$PDVC_MOD".workflow \
  --runs "$PDVC_RAW"/review/calibration_for_fit/runs.json \
  --probe "$PDVC_RAW"/m1_phase_envelope_r1/joint_capacity.json.gz \
  --probe "$PDVC_RAW"/m3_phase_envelope_r1/joint_capacity.json.gz \
  --environment "$PDVC_RAW"/environment.json --out "$PDVC_RAW"/freeze/fit
```

위 Fit 명령은 인수의 형태를 보여 준다.
최종 Fit 재현에는 `solver_receipt.json`의 전체 입력 목록과 SHA-256을 사용한다.
최종 Measurement와 Replay는 Fit에 넣지 않는다.
선택기별로 요청한 Replay 수, 실행한 수, 자격을 갖춘 수를 따로 보존한다.
자격을 갖춘 짧은 Replay가 하나도 없으면 제안 모델은 원래 예측으로 돌아간다.
TriInfer-style 대조는 역사 Short 보정 결과로 돌아간다.
이 경우 두 선택기 모두 실제 Replay를 사용했다고 보고하지 않는다.
자격을 갖춘 Replay가 실행됐지만 SLO를 모두 놓친 경우에는 이 복구 규칙을 적용하지 않는다.
실행하려는 Workload는 JSON으로 지정한다.
모델 Pair, Width, 검증 간격, QPS, 요청 수, GPU 예산과 SLO가 필수다.
입력할 수 있는 Reasoning Deadline은 30, 60, 120, 180, 240, 300초다.
Interactive의 Deadline은 60초다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".optimizer select \
  --bundle "$PDVC_RAW"/freeze/fit/deployment_bundle.json \
  --workload /path/to/workload.json --gpus 0,1 --top-k 3 \
  --out "$PDVC_RAW"/review/example_decision.json

"$PDVC_PY" -B -m "$PDVC_MOD".protocol replay \
  --bundle "$PDVC_RAW"/freeze/fit/deployment_bundle.json \
  --cell /path/to/cell.json --out "$PDVC_RAW"/freeze/example/replay
```

`launch_frozen --help`는 실제 Native 배포 인수를 설명한다.
`replay_suite.json`을 실행한 뒤 `cap_replay` 결과만 별도로 집계한다.
`protocol seal`에 Replay Receipt와 이 집계를 입력한다.
봉인된 Suite를 실행할 때 `launch_frozen --seal`로 계획과 GPU 집합을 확인한다.
같은 Cell의 Arm은 동일한 도착 Trace와 정책을 사용한다.
이어 `evaluate --scope FINAL_HELD_OUT --seal …`로 평가한다.
서로 다른 모델 Bundle의 봉인은 같은 `evaluate` 실행에 넣지 않는다.
`final_evidence.py`는 Bundle의 SHA와 봉인을 확인한다.
종료한 GPU Scope만 모은다.
누락된 Arm은 `inventory.json`에 기록한다.
`paired`는 전체 측정 시작을 보존한다.
`paired_warm_qualified`는 두 Arm이 모두 Warm 기준을 통과한 쌍을 따로 집계한다.
Warm 자격은 성능 SLO 또는 품질 비열등성과 같지 않다.
하나의 Replay를 여러 독립 시작에서 쓸 수 있다.
평가는 Replay 참조 수와 고유 Receipt 수를 구분한다.
실패한 Arm을 포함한 실제 예약 비용은 `budget.py`를 사용한다.
`replay_audit.py`는 봉인한 짧은 Trace의 SHA를 확인한다.
같은 배치의 최종 결과와 순위를 비교하되, 두 단계 사이의 인과 효과를 추정하지 않는다.
`feedback_residency.py`는 동일 상주 V Route 대조의 후속 생성 Gate를 집계한다.
`--counterexample`은 같은 3GPU 부하의 다른 배치에서 Host 대기 위치를 비교한다.
분리한 대기 Process의 명령과 상태는 `orchestration/*/wait_*.json`에 있다.
실제 GPU 예약과 짧은 Replay 비용은 다음 명령으로 집계한다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".budget --root "$PDVC_RAW" --out "$PDVC_RAW"/review/cost_receipt
```

`analysis_tables --resource-root`는 실제 측정 구간의 Shared-resource 표를 추가한다.
Native 실행의 절대 시각과 20초 GPU 표본을 맞춘다.
같은 구간의 다른 GPU 예약과 NVLink Counter 표본을 기록한다.
GPU 표본은 Kernel Active Time이 아니다.

## 평가, 그래프 및 Viewer 재현

먼저 같은 Bundle SHA를 가진 봉인만 선택한다.
아래 예시는 두 개의 Core Beam 셀이다.
별도 Broad Bundle의 결과는 같은 평가 명령에 넣지 않는다.

```bash
export PDVC_BUNDLE="$PDVC_RAW/review/auto_core_solver/deployment_bundle.json"
export PDVC_M1_SEAL="$PDVC_RAW/freeze/m1_final_beam_2g/frozen_receipt.json"
export PDVC_M3_SEAL="$PDVC_RAW/freeze/m3_final_beam_2g/frozen_receipt.json"
export PDVC_EVAL="$PDVC_RAW/review/reproduction_core"
export PDVC_ANALYSIS_PY=/home/esjung/.venvs/looped-pd-abc/bin/python

"$PDVC_PY" -B -m "$PDVC_MOD".final_evidence --root "$PDVC_RAW" \
  --bundle "$PDVC_BUNDLE" --seal "$PDVC_M1_SEAL" --seal "$PDVC_M3_SEAL" \
  --out "$PDVC_EVAL"

"$PDVC_PY" -B -m "$PDVC_MOD".replay_audit --top-k 3 \
  --evaluation "$PDVC_EVAL"/r3/evaluation.json \
  --seal "$PDVC_M1_SEAL" --seal "$PDVC_M3_SEAL" --out "$PDVC_EVAL"/replay_audit

"$PDVC_ANALYSIS_PY" -B -m "$PDVC_MOD".figures --bundle "$PDVC_BUNDLE" \
  --runs "$PDVC_EVAL"/native/runs.json --evaluation "$PDVC_EVAL"/r3/evaluation.json \
  --replay-eval "1:$PDVC_EVAL/r1/evaluation.json" \
  --replay-eval "3:$PDVC_EVAL/r3/evaluation.json" \
  --seal "$PDVC_M1_SEAL" --seal "$PDVC_M3_SEAL" --raw-root "$PDVC_RAW" \
  --proposed A0_R3 --out "$PDVC_EVAL"/figures

"$PDVC_PY" -B -m "$PDVC_MOD".viewer --seal "$PDVC_M1_SEAL" --seal "$PDVC_M3_SEAL" \
  --evaluation "3:$PDVC_EVAL/r3/evaluation.json" \
  --evaluation "3:$PDVC_EVAL/interactive_r3/evaluation.json" \
  --out "$PDVC_EVAL"/pdv_placement_optimizer_interactive.html

node poc_flashvep/pdv_capacity_aware_placement/test_viewer.cjs \
  "$PDVC_EVAL"/pdv_placement_optimizer_interactive.html
```

그래프의 `figure_manifest.json`에 Caption과 증거 상태가 있다.
PNG 및 PDF와 같은 이름의 CSV가 원본 값을 보존한다.
Core와 Broad는 따로 평가한 뒤 하나의 Viewer에 넣을 수 있다.
Viewer는 파일을 직접 열 수 있다.
`repeat_audit.py`는 별도로 등록한 같은 설정의 JIT 재실행을 확인한다.
재실행으로 원래 Regret이나 배치 결정을 바꾸지 않는다.

`budget_transfer_audit.py`는 6/8GPU 자료 없이 고정한 Core의 8GPU 예측을 별도로 검증한다.
GPU 예약과 원본 측정이 모두 예측 봉인 다음인지 확인한다.
이 예측은 Broad의 실제 최종 홀드아웃이 아니다.
같은 Trace의 품질 및 검색량 비교도 기록한다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".budget_transfer_audit --root "$PDVC_RAW" \
  --forecast "$PDVC_RAW"/design/scale_eight_precalibration_forecast.json \
  --runs "$PDVC_RAW"/review/auto_pressure8/runs.json \
  --out "$PDVC_RAW"/review/example_8g_budget_transfer.json
```

`window_sensitivity.py`는 동일한 실제 도착과 완료에서 관측 창의 경계만 바꾼다.
원래 등록한 지속 상태를 먼저 재현한다.
`denominator_audit.py`는 같은 배치의 Deadline 완료 수를 공통 관측 분모로 나눈다.
등록 분모에 있는 Drain 효과와 완료 수의 효과를 구분하는 사후 진단이다.
`--evaluation` 및 `--runs`에는 같은 봉인 검증의 Evaluation과 Native Index를 사용한다.

`request_receipts.py`는 원본 SHA와 Index의 지연 및 완료 수를 검증한다.
질문 텍스트를 제외한 요청별 시각과 검증 결과를 압축한다.
전체 Search DAG와 Token Trace는 원래 GPU 저장소의 같은 SHA 원본을 사용한다.
대체 창이 서로 겹치므로 독립 서버 반복으로 세지 않는다.
공식 Regret과 적격 판정은 변경하지 않는다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".window_sensitivity --root "$PDVC_RAW" \
  --runs "$PDVC_RAW"/review/auto_pressure6/runs.json \
  --runs "$PDVC_RAW"/review/auto_pressure8/runs.json \
  --out "$PDVC_RAW"/review/example_capacity_windows
```

`verifier_arrivals.py`는 Native 원본의 Worker별 Scoring 제출을 센다.
50, 250, 500 및 1,000 ms Window의 후보 분포를 보존한다.
실제 도착은 Search가 만든 결과다.
미래 배치 예측의 입력으로 사용하지 않는다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".verifier_arrivals --root "$PDVC_RAW" \
  --runs "$PDVC_RAW"/review/auto_pressure8/runs.json \
  --case agg8 --case hybrid_5g3v --case hybrid_6g2v \
  --out "$PDVC_RAW"/review/example_scoring_arrivals
```

## 단위

- P는 논리 Context Token과 Native Prefix Miss를 구별한다.
- D는 폐기된 Branch의 생성 Token을 포함한다.
- Scoring V는 실제 Candidate 수로 계산한다.
- Generative V는 Critique Input, Critique Output 및 Verdict Input을 구별한다.
- Wave Rate는 유효 Host 처리율이다. 물리 Kernel 시간이 아니다.
- 사전 Calibration의 관측률은 최대 지속 가능 용량이 아니다.
- 실제 정답, 검색 후 출력 길이 및 미래 Queue는 최종 예측 입력에 넣지 않는다.

## 기본 검증

```bash
"$PDVC_PY" -B -m unittest "$PDVC_MOD".test_contract -v
```

원본 Raw Trace에는 요청별 Timeline과 모델 출력이 있다.
Git Payload에 포함하지 못한 Raw 파일은 원래 서버 경로에 보존한다.
Archive Ledger의 SHA-256으로 해당 파일을 확인한다.

AMC23의 원본 채점은 변경하지 않는다.
`contest_audit`는 Manifest SHA와 요청 ID를 확인한다.
이미 추출한 정수값의 표기 차이만 별도 파일에서 다시 채점한다.

```bash
"$PDVC_PY" -B -m "$PDVC_MOD".contest_audit \
  --manifest "$PDVC_RAW"/workloads/amc23_history.json \
  --raw "$PDVC_RAW"/m1_dev_contest_2g/agg2/amc23_bon4.json.gz \
  --raw "$PDVC_RAW"/m1_dev_contest_2g/gen_v/amc23_bon4.json.gz \
  --out "$PDVC_RAW"/review/amc23_numeric_audit.json
```
