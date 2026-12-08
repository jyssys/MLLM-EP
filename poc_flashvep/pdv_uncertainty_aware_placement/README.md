# Verification-aware PDV profiling

[실험 계약](../reports/pdv_uncertainty_aware_placement_poc_spec.md)을 먼저 읽는다.
이 디렉터리는 새 데이터 분할, 이전 원본의 재구성 및 배치 선택을 담당한다.
모델 실행은 이전 Native vLLM Worker를 사용한다.

[최종 결과](../reports/pdv_uncertainty_aware_placement_final_summary.md) · [재현 절차](REPRODUCE.md) · [증거 묶음](artifacts/README.md) · [그림과 Viewer](figures/README.md)

## 결과 경계

과거 Trace의 일부만 읽은 결과는 Offline Prefix 재구성이다.
완료 시각과 비용을 사후에 참조하는 Oracle은 온라인 결과가 아니다.
실제 연장 프로파일은 같은 서버와 같은 대기 상태에서 제출을 계속한다.
진단과 최종 배포의 문제 및 도착 Seed를 분리한다.

## 실행 순서

1. `datasets`로 이전 문제를 제외하고 새 분할 Receipt를 기록한다.
2. `trace_facts`와 `oracle`로 기존 실패를 재구성한다.
3. `joint`와 `uncertainty`를 별도 보정 자료에 적합한다.
4. `study`로 같은 GPU 비용 상한의 비교를 등록한다.
5. `launch --portfolio`로 이전 Native Worker를 예약하고 관측한다.
6. `confirm_study`로 배치 선택, 소스, Receiver와 Final 분할을 고정한다.
7. `launch --final-lock`으로 새 문제의 각 배치를 실행한다.
8. 이전 `measure`로 Native Metric을 모은 뒤 `evaluate`로 선택과 실측을 비교한다.
9. `compare_profiles`, `budget_receipts`, `forecast_eval`로 실제 비용과 잠근 선택을 감사한다.
10. `evidence_figures`로 영어 PNG·PDF·CSV 및 외부 의존성이 없는 HTML을 생성한다.

각 모듈의 `--help`에 입력 경로와 선택지가 있다.
기본 Candidate는 기존 Native TP1 Worker를 사용한다.
물리 GPU 예산은 Worker 수가 아니다.
TP 대조에는 이전 Native TP Launcher를 사용한다.

`portfolio`는 같은 실행의 Open-loop 제출을 연장할 수 있다.
Successive Halving의 재시작은 별도의 실행이며 비용에 포함한다.
측정 시점에 아직 끝나지 않은 요청은 성공으로 세지 않는다.
오래 관측한 후보가 Drain 분모만으로 유리해지지 않도록, 적응형 관측에는 제공률을 기준으로 한 Deadline 비율도 기록한다.
정식 평가는 공통 마감 분모와 Drain 포함 분모를 함께 사용한다.

GPU 없이 시간 순서 검사를 실행할 수 있다.

```sh
python -B -m poc_flashvep.pdv_uncertainty_aware_placement.test_protocol
```

Viewer는 Node와 실제 생성 HTML을 사용해 모든 등록 Filter를 검사할 수 있다.

```sh
node poc_flashvep/pdv_uncertainty_aware_placement/test_viewer.cjs /absolute/path/pdv_adaptive_placement_interactive.html
```
