# Method II 재현 절차

## 환경과 입력

실험 코드의 Parent는 `15bfdae3107d0dd90833f524647cf8cf77402bf7`이다.
기존 Native vLLM Worker와 Search 계약을 사용한다.
이번 변경은 GPU Model Forward를 새로 구현하지 않는다.
새 코드는 Coordinator의 시점 관측, Profile 예산 및 배치 평가에 있다.
정확한 모델 경로 및 버전은 원자료의 `snapshot_map.json`과 `environment.json`에 있다.

서버의 Method 원자료 루트는 `/home/esjung/external/pdv-uncertainty-aware-20261207`이다.
가정한 경로가 다르면 네 변수에 실제 위치를 지정한다.
원래 사용자 Git Checkout이나 원자료를 수정하지 않는다.
실제로 실행할 때는 승인된 물리 GPU 집합을 다시 확인한다.

```sh
PDVU_ROOT=/home/esjung/external/pdv-uncertainty-aware-20261207
PDVU_PREVIOUS=/home/esjung/external/pdv-capacity-aware-20261206
PDVU_SHARED=/home/esjung/MLLM-EP-github
PDVU_NATIVE=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python
PDVU_CTL=/home/esjung/.venvs/looped-pd-abc/bin/python
PDVU_MODULE=poc_flashvep.pdv_uncertainty_aware_placement
```

분할 Receipt의 Manifests, SHA-256 및 Model Revision을 유지한다.
`split_audit`는 원래 Method와 Motivation의 정규화된 문제 텍스트를 비교한다.
`post_motivation_split_audit.json`의 해시는 Final Seal에 기록된다.
공개 문제의 훈련 데이터 중복을 검사하는 도구는 아니다.

## 새 Profile 비교

아래 명령은 같은 QPS, 후보 및 물리 GPU 집합을 등록한다.
같은 상한 아래 서로 다른 Policy를 준비한다.
이 명령 자체는 GPU를 사용하지 않는다.
`--tag`와 출력 이름은 매번 새 값을 사용한다.

```sh
"$PDVU_CTL" -B -m "$PDVU_MODULE.study" \
  --root "$PDVU_ROOT" \
  --bundle "$PDVU_PREVIOUS/review/auto_broad_solver/deployment_bundle.json" \
  --joint "$PDVU_ROOT/design/calibration_joint_p1.json" \
  --design m1_2g --tag example_core2 \
  --policy tri --policy emp --policy halving --policy queue --policy phase
```

`launch --portfolio`로 등록한 각 Policy를 실행한다.
Scope는 GPU 점유를 확인한다.
확인한 승인 Burner만 정지한다.
예약 종료 뒤 해제한 GPU의 Burner를 복구한다.
원래 실험에서는 서로 겹치는 Scope를 `--after`로 분리했다.

```sh
"$PDVU_CTL" -B -m "$PDVU_MODULE.launch" \
  --root "$PDVU_ROOT" --base "$PDVU_SHARED" --native-python "$PDVU_NATIVE" \
  --portfolio "$PDVU_ROOT/design/m1_profile_example_core2_phase.json" \
  --name m1_profile_example_core2_phase --pair m1 --gpus 6,7 --affinity 144-191 \
  --preflight
```

`--preflight`는 점검만 한다. 이를 제거하면 승인 Scope를 요청한다.
이 예제는 전체 비교 중 한 Policy의 Command다.
나머지 등록 Policy에도 같은 승인 GPU 집합과 분리한 Scope ID를 사용한다.

## Native Final과 분석

모든 Profile Lease를 보존한다.
`confirm_study`는 실제 선택과 비용을 먼저 읽는다.
따로 등록한 대조는 `--supplement`로 합친다.
후보, Source, Seed와 문제 분할을 잠근다.
`launch --suite --final-lock`은 일치하는 명령만 실행한다.
기동 후에도 GPU 사용은 Lease Scope를 따른다.
이미 본 Final 데이터를 새 방법의 독립 Hold-out으로 다시 쓰지 않는다.

기존 `poc_flashvep.pdv_capacity_aware_placement.measure`로 Native Index를 만든다.
`evaluate --locked`는 Scope, 문제와 도착선 및 선택을 대조한다.
`compare_profiles`는 실제 Profile GPU-seconds로 비교한다.
`forecast_eval`은 고정한 배치의 요청당 실제 작업량과 등록 예측을 비교한다.
`budget_receipts`는 실험 예약과 승인 Burner 시간을 구분한다.
`evidence_figures`는 등록 Study 및 잠근 Native 결과만 합친다.

과거 원자료의 일부를 잘라 만든 관측은 Offline이다.
Profile의 실제 중단과 같은 실행에서의 제출 연장은 Native다.
결정을 내린 Profile은 비용에 포함한다.
독립 Final과 Restricted Best를 확인하는 비용은 별도다.

## 종료한 실행의 증거 묶음

아래 명령은 이미 끝난 Scope만 읽는다.
`--runs`와 `--heldout`은 필요한 경우 여러 번 지정한다.
동일한 Final 시작을 독립 Family처럼 두 번 넣지 않는다.
출력 폴더는 새 경로를 사용한다.

```sh
"$PDVU_CTL" -B -m "$PDVU_MODULE.analysis.receipt_index" \
  --root "$PDVU_ROOT" --out "$PDVU_ROOT/review/example_receipts" \
  --runs "$PDVU_ROOT/review/core2a_heldout/runs.json" \
  --heldout "$PDVU_ROOT/review/core2a_heldout/heldout.json"

"$PDVU_CTL" -B -m "$PDVU_MODULE.analysis.paper_figures" \
  --out "$PDVU_ROOT/review/example_figures" \
  --heldout "$PDVU_ROOT/review/core2a_heldout/heldout.json"
```

상위 Suite의 `COLLECTED`는 모든 Native Client의 성공을 보장하지 않는다.
장부는 각 Client 종료 코드, 원본 SHA-256, 누락, 예약 전 취소를 따로 기록한다.
그림은 실제 완료한 Family만 사용한다.
관측한 Regret과 Profile 예약 비용을 같은 지원 집합에서 비교한다.
미측정 또는 Diagnostic Arm으로 새로운 성능 결과를 만들지 않는다.

GPU 예약 전 대기의 만료를 피하려면 `analysis.renew_waits`를 사용한다.
이 명령은 실제 예약한 Scope를 갱신하지 않는다.
기존 Plan, 분할, 예산과 GPU 집합을 변경하지 않는다.
새 Study의 Scope ID를 사용해 Final 선택을 잠근다.
이는 실행 조건을 바꾼 재시험이 아니다.
실행 전 Python의 `os.pidfd_open` 지원을 확인한다.
대기 갱신 Receipt의 새 Study는 `analysis.durable_release --only --renewed-study`로 연결할 수 있다.
이 수집기는 기존 Study의 SHA-256과 고정 설정을 대조한다.

`analysis.prime_suite`는 별도로 등록한 Sampler 시작 대조용이다.
기존에 잠근 성능 결과에 소급 적용하지 않는다.
Native HTTP에 추가 Warm 요청을 제출한 뒤 기존 Warm-up과 측정을 그대로 수행한다.
정답이나 Final Trace를 Warm에 사용하지 않는다.
요청한 분기 폭을 실제 Native Batch 폭으로 쓰지 않는다.

## Hidden Demand

`design/hidden_matched_native_reg_v1.json`에 동일 Plan, 후보 순서 및 실제 GPU 상한이 있다.
`analysis.hidden_portfolio`는 해당 Plan의 Client 위험 관측만 바꾼다.
과거 보정 파일과 실행 Source의 SHA-256이 달라지면 실행하지 않는다.
`analysis.seal_hidden_confirm`은 먼저 실제 Profile의 선택과 Lease 비용을 잠근다.
그 뒤 새 확인 분할을 등록한다.

다음 명령은 이미 수집한 원자료만 읽는다.
첫 명령에서 이전 Archive의 분류 오차를 도표로 만든다.
둘째 명령에서 단일 단계의 Native Sequence 한도를 변경한 대조의 제출 속도를 계산한다.
온라인 Predictor는 종료한 Trace의 미래 이벤트를 입력으로 사용하지 않는다.

```sh
"$PDVU_CTL" -B -m "$PDVU_MODULE.analysis.hidden_figures" \
  --ablation "$PDVU_ROOT/review/hidden_demand_v2/hidden_demand_ablation.json" \
  --out "$PDVU_ROOT/review/example_hidden_figures"

"$PDVU_CTL" -B -m "$PDVU_MODULE.analysis.hidden_axes_eval" \
  --root "$PDVU_ROOT" --receipt "$PDVU_ROOT/design/m1_dev_hidden_capacity_axes.control.json" \
  --index "$PDVU_ROOT/review/hidden_capacity_axes/runs.json" \
  --out "$PDVU_ROOT/review/example_hidden_axes"

"$PDVU_CTL" -B -m "$PDVU_MODULE.analysis.hidden_native_audit" \
  --root "$PDVU_ROOT" --registry "$PDVU_ROOT/design/hidden_matched_native_reg_v1.json" \
  --heldout "$PDVU_ROOT/review/hidden_matched_heldout/heldout.json" \
  --out "$PDVU_ROOT/review/example_hidden_native.json"
```

세 번째 명령은 실제 예약 비용과 관측 시점의 정지 또는 연장 사유를 추출한다.
동일한 상한은 동일한 지출을 뜻하지 않는다.
새 정책이 직접 발생시킨 연장과 기존 Queue 규칙의 연장을 분리한다.
이전 Profile을 재사용한 기준선에는 기존 실제 Profile 비용을 적용한다.
