# PD + Test-time Scaling / D-assisted Speculative Prefill — 종합 결론

**신규 온라인 Method의 GO는 두 Track 모두 확인하지 못했다.** Track A에서 같은 문제의 생성 길이에는 공통 특성이 있었다. 하지만 가장 강한 Agg의 최종 답변 지연을 이기지 못했다. Track B에서 미리 압축한 입력은 Native PD의 TTFT를 줄였다. 실제 D-side SP는 품질과 Decode 안전 기준을 통과하기 전에 실행하지 않았다.

| 항목 | Track A: PD + TTS | Track B: PD + SP |
|---|---|---|
| 확인된 Phenomenon | 같은 Prompt의 관측 분기 길이 상관. 분산 시 Prefix KV 복제 비용 발생 | Target 입력 감소는 실제 P/D 전송과 Serving 지연에 영향. 품질은 Task별로 달랐음 |
| 가장 강한 Baseline | 최종 답변 지연: Agg TP2×2. Joint Goodput: Agg DP4 phased APC | Decode와 Joint Goodput: Native PD. TTFT 단독: Agg DP2 |
| 실제 Online 개선율 | N=8에서 1P/3D 분산이 같은 PD의 집중 대비 최종 답변 p95 −3.37%. Agg TP2×2 대비 +33.25% | 진짜 D-assisted SP 미측정. 사전 압축의 TTFT를 실제 Method 성과로 보지 않음 |
| 정확도 | Sample 수와 Seed 동일. N=8 Majority 24/32–26/32. 비열등성 미확정 | 적응형 128개에서 F1 −0.15%p [−4.45, +4.26]. Qasper −5.73%p |
| Decode SLO | N=8에서는 95% 미달. N=16 PD 분산은 16/16 통과했으나 TBT p99·TPOT p95 상대 기준 실패 | Native PD 자연 64/64 통과. D-side Draft 보호는 미측정 |
| Multi-GPU 신규성 | 분산과 KV 복제의 실제 비용을 계량. 신규 Predictor 또는 Migration은 미입증 | 과거 D 유휴와 Draft 비용을 분리. 실제 안전한 동시 실행은 미입증 |
| 기존 연구 중복 | Shared Prefix, Static Placement, 분기 종료·복제와 구분 | SP Salience와 32-Token 구간은 선행연구에 있음. Deflection은 별개 |
| 남은 문제 | Stock PD 직접 `n>1` 지원, 장기 Decode Tail, 더 큰 자연 워크로드 | 긴 문서의 근거 손실, Draft Tail, 품질을 통과한 적격 SP 및 안전한 D 시점 |
| 판정 | `GO_PHENOMENON_ONLY` | `NO_GO_QUALITY`, 검사한 정책에 한정 |

## 가장 중요한 분리

1. Track A에서 분기를 더 많은 D에 보내면 TTFT가 크게 줄 수 있다. 최종 답변은 마지막 분기까지 기다린다. N=8에서 PD 1P/3D 분산의 TTFT p95는 147ms였지만 최종 답변 p95는 111.10초였다. 가장 빠른 Agg의 최종 답변 p95는 83.38초였다. 1K Discovery의 완료 지연 이득은 새 고정 출력 대조의 독립 시작 3회에서 재현되지 않았다. 16K 고정 출력에서 분산은 Agg TP2×2보다 완료 p95가 2.837배 길었다 [95% CI 2.528, 3.183].
2. Track B의 준비된 입력은 실제 온라인 계산을 줄였다. 이 측정에는 Draft가 없다. 자연 출력 64개에서 Native PD와 Agg의 Joint Goodput은 각각 33.21, 17.38 Output tok/s였고 Native의 TTFT는 더 길었다. 두 실측은 실제 D-side SP의 개선을 입증하지 않는다.
3. Track A의 비용 중 Prefix 복제는 PD의 GPU 배치와 연결된다. 장기 Decode 및 KV 대기는 Agg에서도 발생할 수 있다. Track B의 Context 제거 품질 손실은 단일 GPU에서도 발생했다. D-side Draft 실행 가능성은 PD의 별도 문제다.

## 다음 실험을 시작할 조건

- Track A: 먼저 적격 Native PD 다중 샘플 경로에서 절대 Decode SLO를 확보한다. 그 뒤에만 통계 규칙을 가장 강한 고정 배치와 비교한다. Capped Token-balance Oracle로 Branch Migration을 정당화하지 않는다.
- Track B: 과제별 품질을 지키는 Context Recovery가 먼저다. 같은 요청에서 유효한 Draft 총 비용과 안전한 실행 단위를 검증한다. 두 조건이 충족되기 전에는 Active Decode에 Draft를 넣지 않는다.

## 실행 환경과 자료

- H100 SXM 8개를 사용했다. Qwen3 원본 BF16과 native vLLM 0.32.0을 사용했다. Arch별 GPU 수, GPU UUID, Prompt/Model SHA, Arrival Seed, 실제 클라이언트 시간 및 실패 로그를 보존했다. 동시 실행이 CPU와 NVLink에 영향을 주지 않았다고 가정하지 않는다.
- Notion 실험 아카이브는 연결된 계정에서 `NOT_FOUND`였다. 이전 공개 GitHub 보고서와 공식 논문·소스를 사용했다. Notion에는 기록하지 않았다.
- 원시 로그에서 온라인 케이스 62개, 요청 1,248개, 분기 7,488개의 지표를 재계산했다. CPU 회귀 검사 9개를 통과했다. 원래 Checkout과 Git Index는 변경하지 않았다. 실험 후 GPU 0–7에서 승인된 Burner의 실제 생성 라운드와 Utilization을 확인했다.
- 첫 GPU 해제부터 마지막 서버 종료까지 약 84분이었다. 서버의 GPU 예약 합계는 9.31 GPU·h였다. 이는 Kernel Busy 시간이 아니며, 별도 단일 모델 품질·Draft 작업은 포함하지 않는다.
- [Track A 상세](pd_tts_branch_parallelism_final_summary.md) · [Track B 상세](pd_salience_speculative_prefill_final_summary.md) · [재현 명령과 증거](../pd_tts_salience_workload_reduction/README.md)

기존 [Prefill Acceleration PoC](https://github.com/jyssys/MLLM-EP/blob/c78568bb533ef6119afd30c07392a3d456db18fb/poc_flashvep/reports/pd_prefill_acceleration_composability_final_summary.md)는 반복 Prefix APC의 효과를 측정했다. 이번 LongBench는 Cold Prompt를 사용했다. 이전 APC의 개선율을 이 실험에 적용하지 않았다. 기존 [Decode Headroom 분석](https://github.com/jyssys/MLLM-EP/blob/ef3efe173ae48c00925ec616bdb5cc4afddf86a2/poc_flashvep/reports/looped_pd_autonomous_prefill_compute_decode_headroom_final_summary.md)과 [Atomic Prefill Crossover](https://github.com/jyssys/MLLM-EP/blob/f4ecea59f36f620c69c4fef09c590bf790802cd9/poc_flashvep/reports/looped_pd_atomic_prefill_qps_crossover_final_summary.md)는 실행을 옮겼다. 이번 Track B는 Target이 실행해야 하는 입력을 줄인다는 점이 다르다.
