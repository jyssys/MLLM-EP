# Dense PDV motivation

이 디렉터리는 Dense Qwen3의 Native vLLM Online 실험을 재현한다.
현재 실험의 [계약](../reports/pdv_dense_motivation_poc_spec.md)에 정확한 비교 경계가 있다.
[이전 배치 연구](../reports/pdv_feedback_aware_placement_final_summary.md)는 이 실험의 결과가 아니다.

## Runtime과 실행 구분

기본 Runtime은 vLLM `0.32.0+cu129`와 NIXL `1.4.1`이다.
원래 Native 런처를 재사용한다.
새 `run.py`는 Native HTTP Client에서 의미 단계 검증 간격과 검증 완료 Receipt를 기록한다.
모델 실행, KV Connector 및 Scheduler를 대체하지 않는다.
34B Llemma는 이전 Native STEP Plugin을 쓴다.

| 파일 | 기능 |
|---|---|
| `suite.py` | 선언한 배치와 Client의 실행 명령 및 독립 Worker 시작을 기록한다. |
| `gpu_scope.py` | 명시한 GPU만 임대한다. 승인된 Burner만 중단한다. 임대 후 빈 GPU의 Burner를 복원한다. |
| `cohorts.py` | Calibration, Warm-up 및 Held-out 문제를 분리한다. |
| `datasets.py` | AMC 2023, OlympiadBench 및 ProcessBench의 고정 Revision을 읽는다. |
| `profile_all.py` | P/D/V Kernel Trace 또는 NVML GPM Counter를 계측한다. 두 경로에 각각 Clean/Profile/Clean 기준을 적용한다. |
| `profile_v.py` | Scoring Verifier의 고정 Native Forward를 계측한다. |
| `colocate.py` | 같은 상주 모델과 KV 용량에서 활성 실행 조합을 바꾼다. |
| `collect.py`, `paired.py` | Host, Native Engine Counter, Deadline, 품질 및 독립 반복을 집계한다. |
| `advisor_selection.py` | 독립 시작으로 확인한 Agg 대조에서 대표 Figure와 Viewer Trace를 고른다. |
| `figures.py`, `viewer.py` | 영어 PNG/PDF 및 Self-contained HTML을 생성한다. |

## 실행 예시

실험용 Worktree의 루트에서 실행한다.
`DENSE_PY`는 Native vLLM 환경의 Python이다.
`GEN_MODEL`과 `VERIFIER_MODEL`은 고정 Snapshot 경로다.
`SOURCE_MANIFESTS`는 입력 Manifest 디렉터리다.
`DENSE_OUTPUT`은 새로운 출력 디렉터리다.
기존 파일과 출력 경로를 재사용하지 않는다.

```bash
"$DENSE_PY" -B -m poc_flashvep.pdv_dense_motivation.suite preflight \
  --suite poc_flashvep/pdv_dense_motivation/configs/m1_dense_calibration.json \
  --model "$GEN_MODEL" --prm "$VERIFIER_MODEL" --manifests "$SOURCE_MANIFESTS"
```

예약과 다른 GPU 작업의 소유권을 검증한 뒤 실행한다.
아래 예시는 빈 2GPU를 이미 확보했다고 가정한다.
같은 포트와 NIXL Side-channel 포트를 다른 작업에서 쓰지 않는다.

```bash
"$DENSE_PY" -B -m poc_flashvep.pdv_dense_motivation.suite launch \
  --suite poc_flashvep/pdv_dense_motivation/configs/m1_dense_calibration.json \
  --model "$GEN_MODEL" --prm "$VERIFIER_MODEL" --manifests "$SOURCE_MANIFESTS" \
  --root "$DENSE_OUTPUT/m1_dense_calibration" --gpus 0,1 --port 22350
```

분석은 완료된 Trace만 연다.
완료한 Trace의 실패 요청은 제외하지 않는다.
`runs.json`과 `runs.csv`의 GPU Clock과 Host Clock은 점유 증거가 아니다.
`profile_summary.json`에서 Observer Gate를 통과한 경우에만 물리 Kernel 집계를 해석한다.
`--gpm` 출력인 `gpm_summary.json`은 별도의 Device Counter다.
이 경로는 Phase당 전용 GPU 한 개를 필요로 한다.
GPU 전체의 구간 활동을 측정하며 Kernel 타임스탬프와 동일하지 않다.

```bash
"$DENSE_PY" -B -m poc_flashvep.pdv_dense_motivation.collect \
  --root "$DENSE_OUTPUT" --out "$DENSE_OUTPUT/review"
"$DENSE_PY" -B -m poc_flashvep.pdv_dense_motivation.viewer \
  --root "$DENSE_OUTPUT" --analysis "$DENSE_OUTPUT/review/runs.json" \
  --out "$DENSE_OUTPUT/review/pdv_motivation_interactive.html"
```

추가 Dataset 다운로드 및 변환에는 `huggingface_hub`와 `pyarrow`가 설치된 별도 Python을 사용한다.
Figure 스크립트에는 `matplotlib`과 `numpy`가 필요하다.
HTML은 외부 서버, 외부 Script 및 네트워크 요청을 사용하지 않는다.
Viewer의 비교 키는 GPU 예산, 실험 Suite 및 도착 Trace를 모두 포함한다.
같은 도착 Trace라도 2GPU와 3GPU를 하나의 선택 항목으로 합치지 않는다.

## 결과와 원자료

[최종 보고서](../reports/pdv_dense_motivation_final_summary.md)에 결과와 검증 범위를 기록한다.
`figures/`에는 실제 Trace를 사용하는 HTML Viewer, 영어 PNG/PDF 및 Figure별 수치 CSV가 있다.
`evidence/analysis/runs.json`은 Param, 품질, Deadline별 Goodput 및 Native Counter를 포함한다.
`evidence/analysis/paired.json`의 성능 CI는 독립 Server Start를 단위로 쓴다.
품질 CI는 고유 문제를 단위로 쓴다.

`evidence/raw/raw_receipts.json`에는 실험 서버에 남긴 원자료와 SHA-256이 있다.
`published`가 없는 항목은 Git에 넣지 않고 실험 서버에 보존했다.
큰 Nsight Capture와 SQLite도 같은 방식으로 가리킨다.
Git에 넣은 Gzip Log는 압축을 풀어 해시를 확인한다.
`evidence/raw/dataset_manifests.json`에는 Pinned Dataset, 입력 선택, 고유 질문 Hash 및 Seed가 있다.
전체 원시 Trace와 원래 입력 Manifest의 서버 경로는 실행 Receipt에 있다.

생성된 Figure를 다시 만들 때는 저장한 선택 JSON을 사용한다.
같은 코드에서 다른 Trace를 선택해 우위 사례를 바꾸지 않는다.
정합성 단위 테스트는 Native GPU를 요구하지 않는다.

```bash
"$DENSE_PY" -B -m unittest poc_flashvep.pdv_dense_motivation.test_contract
```
