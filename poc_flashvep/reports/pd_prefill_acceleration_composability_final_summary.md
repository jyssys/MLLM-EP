# PD + Prefill Acceleration Composability — H100 결과

## 결론

Prefill 가속이 PD에서 반드시 약해진다는 가설은 검증된 반복 Prefix 조건에서 성립하지 않았다. Qwen3.5-9B의 Native APC는 첫 4-arm 비교에서 TTFT p95를 Agg에서는 47.74%, PD에서는 84.62% 줄였다. 그러나 PD의 Decode Tail은 악화됐다. 동일 Trace의 독립 PD 3쌍에서 TTFT p95 비율은 0.145 [95% CI 0.128, 0.164], TBT p99 비율은 2.470 [1.969, 3.099]였다. TPOT p95 비율은 1.166 [1.093, 1.245]였다. Joint Goodput 비율은 1.00261 [1.00179, 1.00342]였다.

여섯 PD 실행의 전체 192개 출력은 같은 Agg 기준과 Token ID가 일치했다. 각 APC ON 실행은 절대 Decode SLO를 31/32(96.875%)에서 충족했다. 하지만 Native APC OFF 대비 TBT와 TPOT의 상대 5% 보호 Gate를 둘 다 통과하지 못했다. 이 결과는 Qwen3.5-9B의 고정 16K/16 반복 Prefix에 한정한다. 일반 4K/128 요청에서는 엄격한 Agg/PD 출력 정합성이 미확정이다.

D에만 APC를 켜면 양쪽 APC ON과 동일하게 65.625 MiB/pull을 전송했다. TBT p99는 9.10 ms였고 32/32개가 Decode를 통과했다. P도 가속한 경우 D 제출 간격이 크게 줄었다. 그 경우 최대 TBT는 반복해서 다른 두 요청의 D 제출→첫 Token 구간과 겹쳤다. 이 대조는 작은 전송량이나 D Cache만으로 Tail을 설명할 수 없음을 보여 준다. 정확한 GPU/Host 기여는 미확정이다.

양쪽 APC를 유지한 채 D의 Sequence 상한만 1로 낮춘 단일 실행에서는 TBT p99가 9.44 ms였고, Decode는 32/32개가 통과했다. TTFT p95는 396.60 ms였다. 기존 상한에서의 세 실행은 317.83–348.95 ms였다. 즉, 기존 Runtime의 Admission 설정으로 Tail을 줄였지만 TTFT 비용이 생겼다. 단일 Start는 5% 상대 비열등성을 입증하지 않는다.

**신규 Multi-GPU Method GO는 없다.** 이번 결과는 P를 가속할 때 D의 Admission과 Decode Tail을 함께 검사해야 한다는 근거다. Idle GPU에 작업을 삽입해도 안전하다는 근거는 아니다.

## Track별 판정

| Track | 판정 | 근거 |
|---|---|---|
| A. Hybrid Attention | 제한된 Trace에서 Tail 재현. 운영 일반화 `HOLD_CORRECTNESS` | Qwen3.5-9B BF16의 Native physical PD는 vLLM 0.26과 0.32에서 동작했다. 일반 4K/128의 v0.32 Agg/PD는 12/32 전체 Token만 일치했다. Native Hybrid를 임의로 끄지 않았다. |
| B. Native Sparse Attention | `BLOCKED_MEMORY` / `BLOCKED_SUPPORT` | 주요 Native Sparse 후보는 동일 정밀도로 P와 D에 상주하지 못했다. 더 작은 후보는 확인한 공식 엔진에서 Native Sparse Backend를 검증하지 못했다. 성능 NO-GO가 아니다. |
| C. Prefill Context Parallelism | Runtime 결함 재현 및 좁은 Correctness Fix | DeepSeek-V2-Lite-Chat의 Native PCP2 P를 사용했다. 기본 Warmup 오류와 ACK에 따른 KV 회수 오류를 분리했다. 순수한 성능 판정에는 별도 품질 Gate가 필요하다. |
| D. Automatic Prefix Cache | Native 가속 유지. 비교 범위 밖 일반화 보류 | Dense 반복 Prefix 점추정에서도 TTFT 감소가 유지됐다. Dense 전체 Token 일치 실패를 분리해 기록했다. Hybrid의 엄격한 비교와 합치지 않았다. |
| E. Native Prefill Backend | `HOLD_CORRECTNESS`; FA2는 `BLOCKED_SUPPORT` | v0.32의 FA3/FlashInfer는 Agg와 PD에서 실행했다. FA3의 TTFT p95 이득 점추정은 Agg 4.67%, PD 12.33%였다. 고정 대조의 엄격한 Token 일치를 통과하지 못했다. v0.26 FA2는 CUDA PTX 호환 오류로 실행되지 않았다. |

## 연구 질문에 대한 답

1. **H100에서 실행 가능한 가속은 무엇인가?** 동일 체크포인트의 Native Prefix Cache와 Hybrid PD를 실행했다. PCP는 확인한 Release에서 두 Runtime 문제를 지나야 실행됐다. B에는 원형 Sparse 성능 측정이 없다.
2. **가속 효과가 PD에서 유지되는가?** Hybrid 반복 Prefix의 Agg와 PD 모두 TTFT가 줄었다. P 전송 전의 호스트 구간도 줄었다. 이 결과를 GPU-exclusive Prefill 가속이나 Hybrid-vs-Dense의 인과효과로 바꾸지 않는다.
3. **무엇이 남는가?** 같은 Arrival Schedule에서 P 가속 후 D에 요청이 더 촘촘히 도착했다. D의 초기 Host 구간이 길어지고 Decode 보호가 깨졌다. 어느 커널 또는 Host 경로가 지연을 유발했는지까지는 확정하지 못했다.
4. **새로운 실행 메커니즘이 필요한가?** 이 캠페인에서는 입증하지 못했다. D의 기존 Sequence 상한 설정이 Hybrid Tail을 완화했다. Native Page128은 DeepSeek P0의 16K/16, Nominal 5 req/s 단일 대조에서 같은 전송량으로 TTFT p95를 644.46→541.09 ms로 줄였다. 이는 기존 튜닝이며, 독립 N3 Method GO가 아니다.

## 재현과 미측정

- [Online 성능과 SLO](pd_prefill_acceleration_online_pareto.md) · [Critical Path 분석](pd_prefill_acceleration_bottleneck_attribution.md) · [선행연구 및 지원 감사](pd_prefill_acceleration_support_prior_art_audit.md) · [후속 후보](pd_prefill_acceleration_method_candidates.md).
- [코드, 명령, Raw Evidence](../pd_prefill_acceleration_composability/README.md) · [GPU와 런타임](../pd_prefill_acceleration_composability/environment.md) · [Dense Figure](../pd_prefill_acceleration_composability/analysis/figures/) · [Hybrid 독립 Start Figure](../pd_prefill_acceleration_composability/hybrid/pd032_apc_paired_n3.pdf).
- [검증 및 GPU 복원 기록](../pd_prefill_acceleration_composability/closeout.md). CPU 테스트 13개, Raw 재계산 140개 Cohort, Dense Manifest SHA-256 11개를 검증했다. GPU 0–7에서 승인된 버너의 실제 생성 라운드를 확인했다.
- Notion 아카이브는 현재 연결에서 `NOT_FOUND`였다. 영문 Spec에 지정된 불변 Git 리포트를 사용했다. 기존 Spec과 결과는 덮어쓰지 않았다.
- 미측정 GPU-exclusive Operator 비용, 장시간 자연 EOS 품질, 검증된 Decode-safe Window 및 최종 신규 방법의 N512 Online 성능은 보고하지 않는다. 지원 차단, 실행 실패, Correctness-only 및 Online Screening을 별개로 기록했다.
