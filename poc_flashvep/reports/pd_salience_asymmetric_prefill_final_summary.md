# Salience-aware Asymmetric Prefill — 최종 보고

## 판정

**연속 선행 실행은 확인했다. 테스트한 구성에서는 온라인 서빙 이득을 입증하지 못했다.** D가 대기 중인 다음 요청의 비중요 Span을 실제로 계산했다. Decode 뒤 중간 상태를 재개했고, 유효한 KV를 P에서 재사용했다. 그러나 가장 강한 vLLM PD 기준선보다 느렸다. 같은 프로토타입 안에서도 TTFT, 상대 Decode 보호, 품질을 동시에 통과하지 못했다. 판정 범위는 이번 모델, Runtime, Workload와 정책이다.

Held80 Natural EOS, 실현 Offered 4.407 req/s, 독립 Start 3회의 평균:

| 방식 | TTFT p95 (ms) | TBT p99 (ms) | TPOT p95 (ms) | Joint 요청/전체 | Joint Goodput (output tok/s) |
|---|---:|---:|---:|---:|---:|
| 강한 vLLM Native PD | 7,726.08 | 17.96 | 7.11 | 50.33/80 | 20.02 |
| 동일 프로토타입 Full | 14,679.04 | 18.87 | 12.33 | 24/80 | 6.53 |
| 연속 Non-salient Partial + Recovery | 14,629.02 | 20.79 | 13.09 | 23.67/80 | 8.08 |

Native PD는 HTTP/NIXL이다. 후보는 같은 모델의 실제 2GPU Open-loop 실행이다. P Queue와 D Continuous Decode Batch가 있다. P는 요청 한 개씩 계산하며, 후보의 Token 전달은 내부 클라이언트 경계다. Native와 후보는 서로 다른 GPU Pair와 Runtime을 사용했다. Native 대비 수치는 설명 비교다. 분할 효과는 같은 Pair와 실행기의 짝지은 Full 대조에서 판단했다. 모든 수치는 Finite Cohort이며 지속 처리 용량이 아니다.

프로토타입과 Native 주 실험 모두 독립 Calibration48을 사용했다. 평가 입력으로 Warm-up이나 Guard 보정을 하지 않았다. 후보의 버퍼 용량은 32,768 Tokens로 미리 고정했다. P-only 후기 FFN은 별도 초기 3개 Start에서 자체 Full 대비 TTFT p95가 10.2% 줄었다. 같은 Native PD보다는 느렸다.

## 필수 질문에 대한 답

1. **계산 차등화와 품질.** 모든 Token을 유지한 BM25 Late-FFN 정책은 Held80 품질 기준을 통과했다. F1 +0.25%p, 95% CI [0.00, +0.54]%p였다. 앞 계층이나 더 많은 FFN을 줄이면 같은 결과를 얻지 못했다.
2. **비용 대비 추정기.** 이번 보정의 동일 축소 설정에서는 CPU BM25가 가장 나았다. 평균 6.25ms였다. 0.6B Look-ahead는 Draft 포함 316.47ms였고 F1도 낮았다. 이는 모든 Salience 문제의 순위가 아니다.
3. **Draft-free 가능성.** 후기 FFN 계산을 줄이는 좁은 경우에는 충분했다. 독립 Span의 생략 문맥을 구별하거나 복구하는 데 충분하지 않았다.
4. **실제 D 선행 계산.** 독립 보정 Natural80에서 재사용은 7, 16, 24/80이었다. Resume은 1, 4, 5회였다. Resume 후 실제 재사용한 요청은 1, 4, 4건이었다. 각 Start에서 79/80건의 Salience 추정이 P 시작 전에 완료됐다. 스케줄러는 Arrival 전 Prompt를 받지 않았다.
5. **상태 결합.** D가 로컬 KV를 소유했다. P는 원래 위치에서 부족한 Query를 처리했다. D로 P의 변경된 KV만 넘긴 뒤 유효한 Row를 결합했다.
6. **계산 의존성.** Selective Recovery는 해당 계층의 Attention 전에 KV를 갱신했다. 정확한 연속 Prefix는 Causal 상태를 유지했다. 독립 Span은 원래 위치를 복원해도 앞 문맥의 부재를 해결할 수 없었다.
7. **복구량.** R5–R50을 검사했다. 비용 대비 품질 기준을 통과한 Recovery 비율은 없었다. R100은 동일 실행 경로에서 정합성을 회복했지만 추가 D 계산을 낭비했다. Held80의 1,024-Span/R20/FFN 축소는 Qasper −10.24%p, MuSiQue −8.14%p였다.
8. **전체 계산량.** 연속 축소 Span에서 P의 구조적 연산은 Start별 0.38%, 1.28%, 1.68% 줄었다. D와 Recovery, 폐기 작업을 더한 총 Target 감소는 0.13%, 0.46%, 0.63%였다. Drafter가 있는 Arm에서는 Draft 비용을 별도로 기록했다.
9. **단순 연산 이동과 구분.** Exact Prefix에서는 P 연산만 줄고 전체는 늘었다. 비중요 Span은 총 Target 연산도 소폭 줄였다. 실제 TTFT 개선으로 이어지지는 않았다.
10. **Decode 보호.** Natural80의 절대 Decode SLO는 후보에서 80/80, 80/80, 79/80이었다. TBT p99의 후보/Full 비율은 1.072, 1.014, 1.224였다. 세 Start 중 두 Start의 점추정이 상대 5% 기준을 넘었다. TBT 및 TPOT의 상대 비열등성을 확인하지 못했다.
11. **가장 강한 비교.** Native PD를 이기지 못했다. Agg DP2는 별도 Fixed16/Natural 화면에서 TTFT가 낮고 Decode Tail이 컸다. 강한 Agg+SP 통합 및 동일 조건 비교는 미실행이다.
12. **KAIROS/FluidPD.** 직접 비교하지 않았다. 논문 내 수치로 상대 우위를 계산하지 않았다. 이 PoC의 Exact Prefix는 단순 연산 이동 대조다. 전체 요청 Deflection이나 FluidRole의 재현이 아니다.
13. **이전 SP 문제.** 1.7B Keep70에서 원래 RoPE 위치를 유지한 Held80 대조는 품질을 회복했다. 그러나 실제 P Draft 포함 TTFT p95가 14.33초에서 32.01초로 악화됐다. D Draft는 실제 실행을 시작했으나 두 번 모두 첫 quantum이 Guard를 넘었다. 준비 완료는 0/64였다.
14. **후속 연구.** 최근접 문제는 Split 비율이 아니다. 앞 문맥을 보존하는 저비용 상태와, 첫 작업 준비까지 포함한 D 작업 단위의 상한이다. 후기 FFN 축소를 강한 Runtime에 넣어 확인할 가치는 있다. 이번 비중요 Span 방식은 같은 조건에서 확장하지 않는다.

## 연속 실행의 세부 성능

같은 프로토타입 Full 대비 짝지은 로그 비율 95% CI는 TTFT p95 0.997 [0.962, 1.032], TBT p99 1.100 [0.865, 1.399], TPOT p95 1.058 [0.794, 1.409]다. 독립 Start가 3개여서 구간은 넓다. Joint Goodput 비율은 1.198 [0.554, 2.590]였다. Joint 통과 요청은 Full에서 각각 24/80이었다. 후보에서는 24, 24, 23/80이었다. 통과 Token 수 차이에는 Natural Output 변화가 포함된다. 이를 처리한 요청 수가 늘어난 결과로 해석하지 않는다.

Fixed32와 Fixed64에서 재사용은 각각 2/64건이었다. 절대 Decode 통과는 63/64와 58/64였다. Full은 두 조건 모두 64/64였다. Fixed64에서 Candidate의 순이익은 확인하지 못했다.

Native P의 Nsight 진단에서 P Kernel Busy 96.83%, P Kernel과 D no-inflight quiet의 중첩 52.38%를 관측했다. Profiler 부하가 TPOT p95 +9.69%, TBT p99 +50.19%였다. 5% 적격 기준을 넘었다. 이 수치는 진단 자료다. 물리 GPU의 Decode-safe Headroom을 확정하지 않는다. 실제 실행은 현재 상태와 짧은 quantum Guard만 사용했다.

독립 보정 3회에서 D Background Host 시간은 408.30, 1,153.36, 1,543.43ms였다. 모두 P의 Host 서비스 구간과 겹쳤다. quantum 종료 시 D Ready Queue가 차 있는 경우는 관측하지 못했다. 그래도 상대 TBT Gate는 실패했다. 직접 Active Decode와 겹친 Kernel을 원인으로 확정하지 않는다.

## 후보별 판정

| Candidate | Quality | Total Work Reduction | P-side Reduction | D Idle 활용 | Online TTFT | Decode Protection | Verdict |
|---|---|---|---|---|---|---|---|
| Exact Cooperative FFN | 표본 FA3 Greedy16 4/4 | 없음 | 일부 FFN 행 이동 | 계층 동기 방식 | 미실행 | 미측정 | `CORRECTNESS_ONLY` |
| Reduced FFN | Held80 품질 통과 | 7.61% | 7.61% | 없음 | 자체 Full 대비 −10.2%; Native보다 느림 | 절대 통과, 상대 미입증 | `GO_PHENOMENON_ONLY` |
| Exact D Prefix | C0 4/4 짧은 생성; 큰 Split Held80 미입증 | −0.09% (폐기 포함) | 3.26% | Fixed16에서 56/64 재사용 | 자체 Full 대비 −4.1%, 단일 Start | 64/64 절대 통과 | `GO_PHENOMENON_ONLY` |
| Partial + Recovery | Held80 및 온라인 비열등성 미입증 | Natural 0.13–0.63% | Natural 0.38–1.68% | 실제 반복 및 Resume | 비율 0.997 [0.962, 1.032] | TBT 상대 Gate 실패 | `NO_GO_ONLINE_BENEFIT` / `NO_GO_INTERFERENCE` |
| D-assisted SP | 준비 완료 없어 품질 판단 불가 | 0% | 0% | 시작 후 Guard 종료 | 64/64 Fallback | 안전한 실행 영역 미입증 | `HOLD_MORE_EVIDENCE` |
| Adaptive Combined / Causal Chain | C0 Greedy16 7/8, 큰 Prefix 품질 실패 | 온라인 수치는 P-only 비용만 반영 | D 추가 이득 없음 | 준비 완료 0 | D 효과 미식별 | 독립 검증 안 됨 | `HOLD_CORRECTNESS` / `NOT_MEASURED` |

## 차별점과 한계

[CacheBlend](https://arxiv.org/abs/2405.16444)는 반복 문서 조각의 KV를 재사용하고 일부 Token을 다시 계산한다. 이 PoC도 KV 설치와 Recovery의 일부 문제를 공유한다. 차이는 이미 도착한 **Cold Request**를 D에서 그때 준비한다는 점이다. [LazyLLM](https://arxiv.org/abs/2407.14057)은 중요 Token의 KV를 선택적으로 계산하고 필요할 때 다시 사용한다. [Speculative Prefill](https://proceedings.mlr.press/v267/liu25g.html)과 [Cross-Family SP](https://arxiv.org/abs/2603.02631)는 Draft 기반 입력 축소 대조다. [LLMLingua-2](https://aclanthology.org/2024.findings-acl.57/)의 학습 추정기는 미실행이다.

[KAIROS](https://arxiv.org/abs/2607.02043)는 Decode GPU에서 전체 요청 Prefill을 처리하는 Deflection을 다룬다. [FluidPD](https://arxiv.org/abs/2610.06917)는 일부 Prefill 이동과 역할 전환을 다룬다. 이번 연구는 총 Target 계산 축소까지 함께 요구했다. vLLM [Context Parallel](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/)은 다른 실제 비교 후보이나 동일 1P+1D 예산으로 미실행이다. 이번 결과로 논문 최초성을 주장하지 않는다.

## 재현과 자료

모델은 Qwen3-8B BF16, Revision `b968826d9c46dd6066d109eabc6255188de91218`이다. Native 30B-A3B는 별도 2GPU Screening만 했다. Held80은 네 Task 각 20건이다. LongBench v1 Revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`에서 만들었다. 모델·이미지·Tensor를 Git에 넣지 않았다. Dataset은 원문에서 재생성한 뒤 SHA256을 확인했다. 연구 아카이브 Notion은 현재 연결에서 `object_not_found`였다. GitHub를 결과 위치로 사용했다.

[재현 절차](../pd_salience_asymmetric_prefill/README.md) · [원자료](../pd_salience_asymmetric_prefill/evidence/) · [전체 표](../pd_salience_asymmetric_prefill/tables/) · [그림](../pd_salience_asymmetric_prefill/figures/) · [실패 기록](../pd_salience_asymmetric_prefill/evidence/failure_ledger.md)
