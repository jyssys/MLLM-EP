# Method II 결과 파일

파일의 원본 경로와 SHA-256을 함께 보존한다.
대용량 Native Trace와 서버 로그는 `/home/esjung/external/pdv-uncertainty-aware-20261207`에 있다.
이 디렉터리에는 재현에 필요한 집계와 증거 지문을 둔다.
원본 없이 계산한 구조상 기대값을 새 실측으로 표시하지 않는다.

| 파일 | 내용 |
|---|---|
| `locked_native_arms.csv` | 등록한 시작과 배치의 실측 성능, 자격 및 품질 |
| `evidence_receipts.json` | Native Trace의 지문, 모델 및 데이터 Revision, 실행 설정, 실패 |
| `profile_comparisons.json` | 기본 Hold-out의 정책별 Regret, 적격 및 실제 Profile 예약비 |
| `runtime_sensitivity.json` | 모든 등록 배치가 Warm/JIT 자격을 충족한 시작만 사용한 대조 |
| `forecast_errors.json` | 사전 등록한 D/V 수요 예측과 고정 Agg 기준의 실측 차이 |
| `hidden_profile_audit.json` | 같은 비용 상한의 Hidden Profile 행동과 별도 확인 |
| `sampler_confirmation.json` | 공통 Sampler 시작 조건의 4GPU 별도 확인 |
| `scale8_paired_h6v2.json`, `scale8_paired_full.json` | 8GPU 4PD/4V의 고정 B1 및 B6 선택과의 paired 비교 |
| `core3_and_mixed_burst_native_audit.json` | Native 두 Profile의 관측 시점과 Burst 신호 Ablation |
| `*_strict_halving.json` | 기존 Probe만 사용한 사전 등록 마지막 Rung 대조의 Native 평가 |
| `gpu_reservations.json` | 물리 GPU 예약 구간, 예약 전 취소 및 비용 |
| `burner_restore.json` | 반환 후 GPU 0–7의 승인 Burner에서 새 생성 진행을 확인한 Receipt |
| `split_audit.json` | 정규화한 문제 문자열의 분할 및 원본 지문 |
| `environment.json`, `snapshot_map.json` | Native 버전, 물리 장치 및 모델 Snapshot 경로 |
| `locks/` | 실행 전에 잠근 선택, Source와 데이터 지문, Halving 추가 규칙 |

Profile의 비용은 실제 예약 GPU-s다.
이 값은 Kernel Active Time이 아니다.
CSV의 완료 또는 정답당 GPU-s는 고정 장치 수에 측정 및 Drain 시간만 곱한 값이다.
이 값에 Weight Loading 및 Warm-up 시간을 포함하지 않는다.
Native Sequence 통계에는 동시에 실행한 요청이 포함될 수 있다.
그 통계의 시간을 더해서 GPU 수요로 사용하지 않는다.
한 번의 Profile 선택을 여러 독립 서버 시작에서 평가할 때 비용을 한 번만 센다.
원래 기준선의 과거 보정에 든 비용은 새 측정 비용과 다르다.
동일한 상한 안의 정책도 실제 지출은 다를 수 있다.

동일한 문제를 새로운 Seed로 사용해도 독립적인 고유 문제 수가 늘어나지 않는다.
기존 문제를 재사용한 Sampler 확인은 기본 Hold-out Regret 집계에 합치지 않는다.
새 Hidden 확인도 별도 분할에서 표와 비용을 낸다.
본문에서 표를 언급할 때 해당 증거의 분모와 자격을 명시한다.

[최종 보고서](../../reports/pdv_uncertainty_aware_placement_final_summary.md) · [재현 절차](../REPRODUCE.md) · [인터랙티브 Viewer](../figures/pdv_adaptive_placement_interactive.html)
