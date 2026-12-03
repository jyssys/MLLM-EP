# Track B — D-assisted Speculative Prefill

## 결론

**`NO_GO_QUALITY` — 이 실험의 0.6B Drafter와 검증한 선택 규칙에 한정한다.** 가장 유망한 적응형 규칙은 Target 입력의 42.70%를 줄였다. 평균 F1은 −0.15%p였다. 그러나 95% 구간의 하한은 −4.45%p였고 Qasper는 −5.73%p였다. 사전 정의한 품질 기준을 통과하지 못했다. D-side Draft는 실행하지 않았다. 실제 D-side SP의 성능은 `NOT_MEASURED`다.

## 데이터와 품질

- Target은 Qwen3-8B다. Drafter는 Qwen3-0.6B다. 둘 다 원본 BF16이다. 실제 Vocabulary Mapping 및 EOS Token ID가 일치했다. 1.7B Drafter는 보정 대조로만 실행했다.
- LongBench v1의 HotpotQA, MuSiQue, Qasper, 2WikiMultiHopQA를 사용했다. 보정 48개, 첫 검증 48개, Span 검증 96개, 적응형 검증 128개다. 마지막 128개는 앞선 Prompt ID와 Context Hash를 모두 제외해 뽑았다.
- 실제 보정 입력은 4,198–17,320 Token이다. 적응형 검증 입력은 4,204–21,979 Token이다. 32K/64K 고정 길이 및 RULER는 검증하지 않았다.
- 요청의 Query, Instruction, Special Token 및 원래 Token 순서를 보존했다. Context 안의 Token만 선택했다. 주 실험은 남은 Token의 Position을 연속으로 배치했다. 별도 오프라인 대조에서 원래 RoPE Position을 사용했다.
- 자연 EOS, Greedy, Cap96으로 품질을 검사했다. 채점은 Reference별 정규화 Token F1의 최댓값이다. 표의 95% 구간은 Task별 짝을 유지한 Request Bootstrap이다. 독립 Server Start의 성능 구간이 아니다.

| `MEASURED_OFFLINE` | N | Target Token 감소 | Full F1 | Candidate F1 | 차이, %p [95% 구간] | 가장 큰 Task 하락 |
|---|---:|---:|---:|---:|---:|---|
| Draft Keep30, 보정 | 48 | 약 70.0% | 51.55% | 53.07% | +1.52 [−3.57, +7.55] | HotpotQA −4.17%p |
| Draft Keep30, 첫 검증 | 48 | 70.00% | 47.10% | 31.38% | −15.72 [−25.89, −6.31] | MuSiQue −25.00%p |
| Span Keep70, 검증 | 96 | 30.00% | 45.26% | 44.85% | −0.41 [−4.38, +3.23] | 2Wiki −5.21%p |
| 적응형 Keep, 별도 검증 | 128 | 42.70% | 40.30% | 40.15% | −0.15 [−4.45, +4.26] | Qasper −5.73%p |

적응형 규칙은 32-Token 구간을 사용한다. 전체 Salience Mass의 80% 이상을 남기는 가장 작은 Keep Ratio를 보정에서 선택했다. 검증 결과로 이 값을 다시 고르지 않았다. 128개에서 EM은 Full과 Candidate 모두 26.56%였다. HotpotQA F1은 +10.21%p였지만 MuSiQue는 −3.38%p였다. 평균이 같다고 각 Task가 안전한 것은 아니다.

같은 Token에서 원래 Position을 복원해도 첫 검증 Keep30의 F1 감소가 남았다. 같은 Transformers SDPA 기준으로 Compact는 −15.28%p, 원래 Position은 −11.31%p [−22.28, −1.27]다. 적응형 128개에서 원래 Position은 −1.46%p [−3.86, +0.88]였다. Position 압축만으로 전체 품질 차이를 설명할 수 없다. 더 큰 1.7B Drafter의 Span Keep70도 보정에서 Full보다 F1이 −1.45%p였다. 이 대조를 Held-out 성능으로 해석하지 않는다.

`MEASURED_OFFLINE`: 적응형 128개의 Target Prefill CUDA Event 중앙값은 Full 403.55ms, Compact 244.11ms, 원래 Position 204.62ms였다. 실제 Target 계산을 줄일 수 있다는 근거다. 이 계측은 고립된 SDPA 실행이다. Drafter, Queue 및 KV 전송을 포함하지 않는다. 다른 코호트의 Draft p95를 이 수치에서 빼서 순이익을 계산하지 않는다.

`DIAGNOSTIC`: 적응형 128개 중 원문에서 두 단어 이상인 정답 문자열을 찾은 요청은 68개다. 그 문자열이 남은 64개의 F1 차이는 +0.40%p였다. 선택한 연속 구간에서 사라진 4개는 −6.53%p였다. 정답 문자열을 보존한 Qasper 7개에서도 −2.83%p였다. 문자열 일치는 지원 근거의 충분조건이 아니다. 소표본의 이 분석에는 정답을 사용했지만, 실제 선택 규칙에는 정답을 사용하지 않았다.

## 실제 온라인 실행

이 표는 같은 H100 2개에서 실행한 단일 Start Screen이다. NIXL, 원본 BF16, KV24 GiB/GPU, KV Block128, 최대 8,192 Batched Token, 최대 64 Sequence를 사용했다. APC는 껐다. 예정 도착부터 TTFT를 계산했다. Joint SLO는 TTFT 5,000ms, TPOT 33ms, 모든 양의 TBT 34ms의 교집합이다. Goodput은 통과 요청의 Output Token을 전체 도착부터 Drain까지의 초로 나눈 값이다.

| `MEASURED_ONLINE_SCREEN` | 조건 | TTFT p95, ms | TPOT p95, ms | TBT p99, ms | Decode 통과 | Joint Output tok/s |
|---|---|---:|---:|---:|---:|---:|
| Native PD | 고정16, QPS 2.12 | 1,205.38 | 6.68 | 13.72 | 32/32 | 34.21 |
| Native PD | 고정16, QPS 4.24 | 2,406.29 | 6.57 | 10.43 | 32/32 | 52.91 |
| Native PD | 고정16, QPS 8.47 | 5,915.01 | 6.53 | 11.18 | 32/32 | 43.03 |
| Agg DP2 | 고정16, QPS 4.24 | 752.80 | 59.86 | 243.12 | 14/32 | 29.14 |
| Agg DP2 | 고정16, QPS 8.47 | 1,638.96 | 225.34 | 469.38 | 2/32 | 5.91 |
| Native PD | 자연 EOS N64, QPS 3.35 | 2,346.44 | 7.00 | 15.26 | 64/64 | 33.21 |
| Agg DP2 | 자연 EOS N64, QPS 3.35 | 840.87 | 182.06 | 287.10 | 36/64 | 17.38 |

자연 EOS에서는 두 Arm 모두 689 Output Token을 생성했다. 같은 요청의 전체 Token열은 61/64에서 일치했다. 총 Token 수가 같다고 모든 답이 같다는 뜻은 아니다. 이 표에서 가장 빠른 TTFT는 Agg였다. Decode 보호와 Joint Goodput을 기준으로 하면 Native PD가 더 강했다. Native PD의 고정16 Token 처리량은 실현 QPS 4.24 및 8.47에서 52.91 및 52.96 Output tok/s였다. 같은 구간에서 TTFT p95는 2.46배가 됐다. 유한 코호트 관측이다. 지속 가능 Capacity를 확정한 결과는 아니다.

### Drafter를 제외한 상한 대조

동일 고정출력 Trace, QPS 4.24에서 미리 압축한 입력을 실제 Serving했다. 다음 표는 온라인 실행을 측정했지만 **SP의 Draft 및 준비 비용을 제외**했다.

| Prepared 입력 | TTFT p95, ms | TPOT p95, ms | TBT p99, ms | Decode 통과 | Joint Output tok/s |
|---|---:|---:|---:|---:|---:|
| PD Draft Keep30 | 329.05 | 6.99 | 10.33 | 32/32 | 68.11 |
| PD Span Keep70 | 961.52 | 7.65 | 17.98 | 32/32 | 63.74 |
| Agg DP2 Draft Keep30 | 147.51 | 10.40 | 23.64 | 29/32 | 62.03 |
| Agg DP2 Span Keep70 | 476.35 | 17.89 | 127.90 | 21/32 | 44.72 |

PD에서 Keep30은 NIXL Counter 기준 전송량이 49.04 GB에서 14.91 GB로 줄었다. 이는 해당 코호트 전송량이다. GPU DMA의 독점 실행시간이 아니다. Span Keep70의 PD TBT p99는 같은 조건의 Native 대비 72.4% 높았다. Draft를 D에서 실행하지 않아도 다른 D 도착 및 Decode 패턴이 생길 수 있다는 증거다. 그러나 이 실험은 Arrival Burst의 독립적인 인과 효과를 확정하지 않는다.

## D에서 실행할 수 있었는가

- P+D Capture 두 번은 TTFT p95가 +5.18%, +6.26% 변했다. D 단독 Capture는 TPOT p95 +8.86%, TBT p99 +11.38%였다. P 단독 Capture도 Gate를 넘었다. 모두 `DIAGNOSTIC`이다.
- 첫 동시 Capture의 P Kernel Busy는 96.63%, D는 32.73%였다. D에 GPU 작업이나 Client에서 제출된 D 요청이 없는 것으로 관측된 구간은 26개였다. 중앙값 133.60ms, p95 359.57ms, 최댓값 720.22ms다. P Kernel 시간의 50.09%가 이 구간과 겹쳤다. 낮은 D Busy가 미래 Deadline까지의 안전한 실행 예산이라는 뜻은 아니다.
- 별도 GPU에서 측정한 0.6B Drafter의 전체 Wall p95는 374.54ms, 1.7B는 458.10ms다. 0.6B의 최대 CUDA Allocator Reserved는 4.46 GiB다. Native D와 Drafter의 동시 상주 또는 KV Admission에 미치는 영향을 이 숫자만으로 확정하지 않는다.
- 0.6B의 256-Token Draft Chunk는 전체 Wall p95가 2,110.93ms였다. 단일 Prefill 단계의 Host p95는 27.17ms다. 매우 긴 관측값도 있었다. Lookahead Token이 전체 처리와 같은 경우는 7/8이었다. 겹치는 선택 위치의 평균 Jaccard는 0.9691이다.
- 같은 GPU에서 KV Cache를 append-only로 예약한 최소 대조에서 총 Wall p95는 1,748.05 → 1,771.67ms였다. 두 방식은 8/8에서 같은 Lookahead와 Top Span 위치를 냈다. 최대 Allocator Reserved는 5.68 → 5.24 GiB였다. 이 수정이 분할 비용을 해결하지는 못했다.
- `OFFLINE_ORACLE`: 374.54ms짜리 Draft는 첫 Capture의 과거 Quiet Window 26개 중 1개에만 들어갔다. 이 비율에는 미래 도착 예측, 작업 준비, KV 예산, 안전 여유가 없다. 실제 Overlap 비율 또는 성능이 아니다.

## 기존 연구와 이후 결정

[Speculative Prefill](https://proceedings.mlr.press/v267/liu25g.html)의 Lookahead Salience 방식을 참고했다. [공식 코드](https://github.com/Jingyu6/speculative_prefill)는 다른 vLLM 및 Transformers 버전을 대상으로 한다. 그 Runtime을 이번 PD에 적용하지 않았다. [Cross-Family Speculative Prefill](https://arxiv.org/html/2603.02631v3)은 32-Token 구간과 위치 처리 등을 이미 평가했다. 본 실험의 연속 구간은 별도 신규 Method가 아니다. [KAIROS](https://arxiv.org/html/2607.02043v1) 및 [FluidPD](https://arxiv.org/html/2610.06917v2)는 작업 배치나 GPU 역할에 초점을 둔다.

진짜 P-side SP, D-side SP, Joint Adaptive SP, KAIROS/FluidPD 실행 비교는 `NOT_MEASURED`다. Prepared Arm은 이들을 대신하지 못한다. Native 대비 15% 개선이나 Decode-safe Headroom을 선언할 수 없다. 다시 진행한다면 품질을 통과하는 Context Recovery와 Chunk 비용 개선이 먼저다. 그 뒤 적격 Native SP와 동일 GPU의 실제 온라인 후보를 비교해야 한다.
