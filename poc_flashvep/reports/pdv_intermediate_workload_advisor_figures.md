# Advisor용 Figure 가이드

모든 실측 Figure의 원본 CSV는 같은 파일명을 쓴다. 그림과 CSV는 `poc_flashvep/pdv_intermediate_workload_discovery/figures/`에 저장한다. 새로운 조건에 대한 예상 수치는 실측 Plot에 포함하지 않는다.

| Figure | 영문 캡션 | 범위 |
|---|---|---|
| 1. Revalidated request critical paths | “Recomputed exposed Host paths reconcile with five archived Native trials. Shares are computed from mean measured times.” | 기존 다섯 조건. 독립 원시 추적 재분석. 물리 GPU 비율 아님. |
| 2. Original token work | “Verifier-output tokens distinguish generative critiques from scoring forwards. Groups, candidates, and physical calls are separate counts.” | 같은 원본 조건의 요청당 작업량. |
| 3. Verification cost continuum | “The native ThinkPRM API examples occupy the 40–60% Host region. Open markers do not claim quality qualification.” | 8,192토큰 56.87%와 2,048토큰 43.79%를 Motivation 사례로 그대로 표시. Host와 물리 수요는 분리. |
| 4. Verification quality and cost | “Fixed first-error quality and end-to-end answer accuracy are separate experiments. Short budgets can remove valid verdicts.” | ProcessBench와 실제 추론을 별도 패널에 배치. |
| 5. Physical demand versus exposed latency | “Per-GPU kernel activity and exposed request latency are different measurements of the same workload.” | 장치 Panel은 자격을 통과한 구간만 표시. PD가 분리 계측되지 않으면 합쳐서 표시. |
| 6. Verification pressure inside offered load | “Native verification pressure and cohort latency change during active arrivals. An outstanding group is not a per-sequence Native queue time.” | 관측 내부 창. Drain이 끝났다는 사실만으로 지속 가능하다고 판정하지 않음. |
| 7. Same-budget placements | “Within each panel, workload, arrival, and GPU budget match. Panels with different loads are not a single comparison.” | P/D/V 배치 비교. 내부 Decode와 Reasoning 지표 구분. |
| 8. Algorithm and system factorial | “The four arms separate changed verification policy from changed placement. A faster arm that lacks valid verification is not a qualified gain.” | 실제 네 Arm. 비교 대상마다 품질과 완료율 확인. |
| 9. Observed workload regimes | “Deployment outcomes are shown only in measured cells. An unqualified cell is not a predicted optimum.” | 측정한 후보와 조건에 한정. 보간 없음. |
| 10. Observed Native timeline | “A measured request shows verification feedback across assigned GPUs. The Host RPC trace and device timeline are separate views.” | HTML과 실제 대표 요청의 정적 대조. |
| 11. Native stage batching | “Closed-wave throughput and latency depend on both phase and context. Submitted wave width does not equal the Native iteration shape.” | 단독 Native Probe. 미자격 JIT 사례는 별도 표시. |
| 12. Computational characteristics | “Structural BF16 intensity and measured GPU activity are shown in separate panels. The modeled roofline is not a hardware counter.” | 모델 구조 계산 및 GPM. 실제 명령 또는 HBM byte 미측정. |
| 13. Active placement with identical residency | “Both GPU directions reproduce the latency difference when only the active V placement changes. Each arm uses one G and one V. This is not a comparison against a tuned two-replica deployment.” | 같은 두 GPU와 모델 상주. 같은 64문제. 별도 Native 시작 세 번이 아님. |
| 14. Search-dependent placement | “PD/V reduced Beam4 p95 in three paired starts. In the single BoN4 comparison, tuned Agg V Pool had lower p95. Each pair uses the same two GPUs and 2.50 req/s.” | 두 Search의 순위 차이. 같은 Search 안에서만 배치 효과를 계산. |
| 15. Independent Search quality and cost | “Beam8 improved accuracy over CoT with higher generation cost. Under the same deployment, wider sampling increased p95 above 30 s.” | 봉인한 256문제의 실제 품질. 다른 Search용으로 배치를 다시 최적화한 결과는 아님. |

Interactive Viewer의 물리 Panel은 동시 실행을 요청에 직접 할당하지 않는다. Host Panel에서 같은 요청의 D→V→D 경로를 강조한다. Native Sequence Queue Sample과 논리 V 그룹 대기도 별도로 표시한다.

Advisor 설명에서는 Fig. 3을 먼저 보여준다. 40–60%의 Host 부하가 실제 실행에서 나올 수 있다는 사례다. 같은 256문제에서 Scoring PRM은 197개, ThinkPRM 8,192토큰은 196개, 2,048토큰은 191개를 맞혔다. 정확도 비열등성과 30초 유효 검증은 다른 기준이다. Fig. 5에는 품질 판정과 별개로 관측한 장치 수요를 보여준다.
