# Static Native PDV

[실험 계약](../reports/pdv_static_adaptive_placement_poc_spec.md) · [체크포인트](CHECKPOINT.md)

같은 두 대 또는 세 대의 H100에서 등록한 Native vLLM 배치를 비교한다.
이번 코드는 기존 Model Forward, HTTP Search, KV 전송과 Sampler Warm을 재사용한다.
새 코드는 등록, 연속 관측, 사전 고정과 표 수집에만 있다.
최종 서비스 중에는 GPU 역할이나 비율을 변경하지 않는다.

## 모듈

| 모듈 | 역할 |
|---|---|
| `datasets` | 이전 문제를 제외하고 고유 문제 분할을 고정 |
| `launch` | 두 대 또는 세 대의 승인 GPU에서 등록 배치를 시험 |
| `client`, `native` | 공통 Warm 및 Native Search 연속 관측 |
| `collect`, `watch` | 닫힌 실행의 출처, 성능 및 실패 수집 |
| `select` | Calibration만 사용해 R/I 배치와 Worker 비율 선택 |
| `frame` | 한 조건의 Profile, 선택 고정 및 독립 시작을 잇는 실행 |
| `interactive_gate` | 기존 R을 보존하고 별도의 I 확인 규칙을 고정 |
| `additional_checks` | 고정 N512 비용과 별도의 I 확인 결과를 감사 |
| `ratio_probe` | 개발 또는 분리한 확인에서 기존 두 PD/V 비율만 대조 |
| `tables` | 실제 Native 실행에서 CSV 아홉 개 생성 |
| `archive` | 닫힌 GPU 예약, Trace 지문, 선택 잠금 및 CSV 보존 |

모든 배치를 시작한다.
짧은 실행에서 명확한 마감 실패가 발생하면 추가 제출을 중단할 수 있다.
이미 제출한 요청은 Drain한다.
관측 부족과 실패는 별도 사유다.
고정한 R과 I 목적에는 각각 독립적인 선택 또는 보류가 있다.
GPU가 대기하는 동안 주어진 승인 Burner를 유지한다.

## 재현

원자료 경로는 `/home/esjung/external/pdv-static-adaptive-20261208`이다.
이 경로를 다른 호스트에서 재사용할 때 모델 Snapshot과 물리 GPU 집합을 먼저 확인한다.
서버가 아닌 CPU에서 프로토콜 검사를 실행할 수 있다.

```sh
python -B -m unittest poc_flashvep.pdv_static_adaptive_placement.test_protocol
```

실험 명령은 외부 루트의 `design/*.registration.json` 및 `jobs/*/spawn.json`과 함께 보존한다.
`watch`는 기존 GPU 작업을 변경하지 않는다.
종료 영수증을 읽은 뒤 `collect`로 생성한 결과를 `review/`에 둔다.
같은 Source가 유지될 때 `tables --input … --out …`로 새 CSV 경로를 만든다.
이미 생성한 출력 경로는 덮어쓰지 않는다.
Runtime Warm/JIT 실패를 적격 Native 배치에서 제외한다.
TTFT 및 Token 간격은 내부 Candidate의 전달 시각이다.
표의 Regret 분모는 같은 독립 시작에서 측정한 적격 후보에 한정한다.
각 지표는 그 지표의 적격 최선과 비교한다.
적격 후보가 없으면 Regret을 보고하지 않는다.
`worker_ratio_pair_telemetry.csv`는 같은 Offer Trace에서 두 비율을 직접 비교한다.
적격 여부는 Warm/JIT, SLO 및 별도 품질 결과와 함께 판단한다.
Native Queue 평균은 물리 GPU의 실행 시간이 아니다.
`ratio_probe --mode ratio_confirm`은 분리한 확인 문제의 두 비율을 실행한다.
이 결과는 여섯 배치의 전체 순위 또는 선택기의 성능이 아니다.

기존 선택 잠금을 사용하여 Final만 실행하려면 같은 `frame` 조건에 `--resume`을 둔다.
이 옵션은 Calibration을 반복하지 않는다.
`--long` 대조는 잠금을 다시 쓰지 않는다. 같은 문제 분할에서 고정 N512의 비용과 선택을 따로 기록한다.
`archive --root … --out …`는 모든 Scope가 닫힌 후 사용한다.
대용량 Native Trace는 외부 실험 루트에 남긴다. 경로와 SHA-256은 아카이브에 포함한다.
`workload_manifest_index.json`은 각 분할의 순서, 문제 지문 및 Seed를 보존한다.
문제 본문, 정답 및 정확한 Native 입력은 이 인덱스에 중복 저장하지 않는다.

같은 서버에서 M1 2GPU의 중간 부하를 재현하려면 아래 조건을 사용한다.
새 실행 Root의 `environment.json`에 승인한 새 마감과 예약 상한을 기록한다.
검증한 모델 Snapshot, `workloads`, Split Audit, 등록한 Agg 개발 결과를 새 Root에 둔다.
실행 전 같은 장치를 다른 실험이 사용 중인지 확인한다.
원본 Scope나 선택 잠금은 덮어쓰지 않는다.

```sh
python -B -m poc_flashvep.pdv_static_adaptive_placement.frame \
  --root "$PDVS_REPRO_ROOT" --base "$PDVS_BASE_CHECKOUT" \
  --native-python "$PDVS_NATIVE_PYTHON" --name m1_core2g_repro \
  --pair m1 --dataset math --gpus 0,1 --cpus 0-43 --port 11200 \
  --qps 2.50 --width 4 --gap 1 --seed 814201 --warm 48 \
  --profile-n 256 --final-n 512 --starts 3 --long \
  --tuning "$PDVS_REPRO_ROOT/review/m1_screen_2g_load.json"
```

이 명령을 실행하는 동안 새 Root의 `watch`를 별도 프로세스로 실행한다.
등록한 원본 Scope와 Native 버전은 아카이브의 `evidence_receipts.json` 및 `gpu_reservations.json`에 있다.
