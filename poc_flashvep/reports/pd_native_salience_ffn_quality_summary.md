# Native vLLM Late-FFN의 품질과 Salience 비용

**BM25와 마지막 9개 FFN을 사용한 정책이 새 LongBench Held192에서 품질 비열등성 기준을 통과했다.** 각 요청의 모든 입력 Token과 Attention을 유지했다. 선택한 비보호 행에서만 FFN 잔차 갱신을 생략했다. Full과 Candidate의 Greedy Token은 177/192건에서 완전히 일치했다. FFN 축소를 무손실이라고 판단하지 않는다.

## 수정 Patch: Held192 자연 출력

CUDA Graph의 버퍼 수명을 수정한 뒤 다시 실행했다. 새 값은 이전 Patch와 합산하지 않았다. GPU 0–1, Qwen3-8B BF16, 3.642 req/s다. 아래 CI는 같은 192개 프롬프트에서 Task별로 짝지었다. 서버를 여러 번 시작한 성능 CI와 다른 표다.

| 비교 | F1 (%) | 변화 (%p), 95% CI | Greedy 일치 | Gate |
|---|---:|---|---:|---|
| 공통 Full → BM25 Late9 P-only | 48.78 → 49.48 | +0.70 [−0.51, +2.25] | 176/192 | 통과 |
| 공통 Full → 같은 Late9 + D Prefix | 48.78 → 49.24 | +0.46 [−0.63, +1.89] | 177/192 | 통과 |
| Late9 P-only → 같은 Late9 + D Prefix | 49.48 → 49.24 | −0.24 [−0.78, +0.05] | 189/192 | 통과 |
| 공통 Full → BM25 Late12 P-only, 별도 2.549 req/s | 48.95 → 48.08 | −0.87 [−3.76, +1.95] | 166/192 | 비열등성 미입증 |

수정 Patch의 첫 세 비교는 192/192건이 완료됐다. 생성 한도에 도달한 건은 없었다. Late9 결합의 Qasper 변화는 −0.22%p, MuSiQue 변화는 −1.05%p였다. Late12는 Qasper −2.11%p, MuSiQue −3.08%p였다. Late12의 평균이 −1%p 이내여도 CI가 기준을 벗어났다. 보정에서 좋아 보였던 Late12를 최종 선택으로 승격하지 않았다.

두 번째와 세 번째 시작에서도 Late9 P-only와 결합은 각각 Full 대비 품질 기준을 통과했다. P-only 대비 결합 F1 변화는 −0.22 [−0.89, +0.29]%p와 −0.11 [−0.76, +0.39]%p였다. 같은 192건을 반복했다. 따라서 이 두 실행을 새로운 384개 Prompt로 세지 않았다. 독립 512-token 체크포인트 실행에서도 P-only 대비 결합 F1은 −0.24 [−0.79, +0.05]%p였다.

별도 GPU Pair의 Agg DP2 B512에서 동일 BM25 Late9를 사용했다. Full 대비 F1 변화는 +0.68 [−0.41, +2.11]%p였다. 품질 기준을 통과했다. FFN 정책의 가치가 PD에만 한정된다고 판단하지 않는다.

[수정 후 P-only](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192/quality_full_vs_ml.json) · [수정 후 결합](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192/quality_full_vs_combined.json) · [같은 FFN 정책](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_natural192/quality_ml_vs_combined.json) · [Late12](../pd_native_salience_ffn_idle_parallelism/evidence/graph_fixed_late12_held192/quality_full_vs_ml.json)

## 최초 Patch: Held192 Native 자연 출력

LongBench v1 원문을 사용했다. Qasper, MuSiQue, HotpotQA, 2WikiMultiHopQA가 각각 48건이다. 이전 보정과 주요 Heldout 자료의 요청 ID 및 문서 해시를 제외했다. 256건을 균등하게 구성하려고 했으나 Qasper의 적격 문서가 55개였다. 동결한 균등 192건을 사용했다.

| Task | 요청 | F1 변화 (%p) | 짝지은 95% CI (%p) |
|---|---:|---:|---:|
| 2WikiMultiHopQA | 48 | +4.17 | [0.00, +9.38] |
| HotpotQA | 48 | 0.00 | [0.00, 0.00] |
| MuSiQue | 48 | −0.64 | [−3.13, +0.97] |
| Qasper | 48 | +0.13 | [−0.09, +0.46] |
| 전체 | 192 | +0.91 | [−0.26, +2.44] |

전체 F1은 48.71%에서 49.62%로 바뀌었다. 전체 CI 하한은 사전 기준 −1%p보다 높다. 모든 Task 점추정은 −5%p보다 높다. 출력 상한 도달은 Full 0건, Candidate 1건이다. 이 품질 Gate는 성능과 Decode 보호 판정을 대신하지 않는다.

## 보호 비율과 Layer 위치

48건의 별도 보정에서 실제 수행한 행만 비교했다. BM25 보호 비율을 10%부터 90%까지 바꿨다. 100%는 생략하지 않은 Full 대조다. 50%에서 마지막 3, 6, 9, 12, 15, 18개 FFN을 비교했다. 9개 생략의 Early, Middle, Uniform 대조도 실행했다.

50%와 Late9에서 F1은 51.50%에서 51.86%로 바뀌었다. Early9는 48.44%, Middle9는 48.02%, Uniform9는 49.18%였다. Late12와 Late15의 평균은 각각 51.59%, 51.50%였다. 보정 평균만으로 새로운 Late12 또는 Late15 정책의 비열등성을 확정하지 않는다. 모든 조합을 실행하지 않았다.

## Look-ahead 대조

같은 원문 Held192에서 작은 Drafter 두 개로 Look-ahead 8을 계산했다. 표의 비용은 오프라인 요청당 평균이다. Online TTFT 개선율이 아니다.

| 정책 | F1 (%) | Estimator 평균 (ms/request) |
|---|---:|---:|
| Full 대조 | 49.25 | 0 |
| BM25, 0.6B 대조 실행 | 49.70 | 6.10 |
| 0.6B Look-ahead | 48.83 | 309.36 |
| BM25 + 0.6B 불확실성 | 49.72 | 315.57 |
| BM25, 1.7B 대조 실행 | 49.70 | 6.11 |
| 1.7B Look-ahead | 48.91 | 346.07 |
| BM25 + 1.7B 불확실성 | 49.21 | 352.12 |

이 설정에서는 Draft-free BM25가 더 효율적이었다. 0.6B 결합의 F1 점추정 이득은 약 +0.02%p였다. 추가 비용을 정당화하지 못했다. RULER 단일 Retrieval 64건은 별도로 실행했다. 두 Arm 모두 모든 출력을 상한까지 생성했다. 자연 종료 품질의 근거로 사용하지 않는다.

[동결 Manifest 영수증](../pd_native_salience_ffn_idle_parallelism/evidence/workloads/held_new192_receipt.json) · [Native 품질 원시 재계산](../pd_native_salience_ffn_idle_parallelism/evidence/ffn_v2_gate/quality_held192.json) · [Estimator 데이터](../pd_native_salience_ffn_idle_parallelism/evidence/quality_estimator) · [보정 Figure](../pd_native_salience_ffn_idle_parallelism/figures/salience_ratio_and_layer_quality.png)
