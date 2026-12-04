# Speculative Prefill 후속 검증

## 품질

동일 새 Held80에서 0.6B와 1.7B Draft를 다시 측정했다. Prepared Prompt의 성능에는 Draft 지연을 포함하지 않는다. Natural EOS를 사용했으며 최대 출력에 도달한 요청을 별도로 기록했다.

| Qwen3-8B Target | Held80 F1 | Full 대비 F1 차이 (95% CI, %p) |
|---|---:|---:|
| vLLM Full | 46.56% | 0 |
| 0.6B Span Keep70, compact 위치 | 43.26% | −3.30 [−9.61, +2.92] |
| 1.7B Span Keep70, compact 위치 | 44.79% | −1.77 [−7.46, +4.01] |
| 기존 Adaptive 재적용 | 41.92% | −4.64 [−10.64, +0.96] |
| 별도 SDPA 대조: 1.7B, 원래 위치 | 46.79% | +0.13 [−0.54, +0.69] |

SDPA 대조에서 Full은 46.66%였다. 같은 선택 행을 압축 위치로 계산하면 44.65%, 차이 −2.00%p, 95% CI [−7.62, +3.72]%p였다. 원래 위치 대조는 해당 Held80에서 품질 기준을 통과했다. 같은 행을 고른다고 RoPE 위치의 차이가 사라지지는 않는다.

공식 [RULER](https://github.com/NVIDIA/RULER)의 `niah_single_1`도 각 길이 16건으로 실행했다. 목표 4K/8K/16K/32K 구간에서 실제 평균은 3,943/8,047/16,231/32,623 Tokens였다. Full, Late FFN, 두 위치의 1.7B Keep70이 모두 16/16 Retrieval을 맞혔다. 모든 결과는 128-token cap에 도달했다. 이 단일 Retrieval Task를 Qasper나 MuSiQue의 대체물로 사용하지 않는다. 32K에서 Target Prefill 평균은 1,464.09에서 930.74ms로 줄었다. Draft 평균 703.18ms를 더하면 1,633.92ms였다.

## 실제 Online과 D Draft

- 기존 0.6B P-side SP는 Draft까지 포함했다. Fixed16 N32에서 TTFT p95가 6.68초에서 13.14초로 늘었다.
- 0.6B 1-look-ahead Layer-resumable scorer를 만들었다. 4,305–17,326 Tokens의 고립 검사에서 전체 51.53–178.02ms였다. 최대 quantum은 2.29–8.75ms였다. 8건 중 7건에서 기존 Draft의 look-ahead ID와 일치했다. 같은 방식의 4-look-ahead에서는 17,326 Tokens 대조의 최대 quantum이 69.86ms였다.
- 동일 1-look-ahead 정책의 실제 P-side SP는 Natural64 TTFT p95를 12.13초에서 10.46초로 낮췄다. F1은 −3.24%p, 95% CI [−9.36, +2.26]%p였다. 적격 성능으로 판정하지 않았다.
- D-side 1-look-ahead도 실제 GPU에서 시작했다. 두 Online 대조에서 첫 quantum이 각각 34.44ms와 30.75ms였다. 12ms Guard가 새 작업을 막았다. 두 실행 모두 준비 완료 0건, 64/64 Fallback이었다. D KV 1,423,966,208 bytes를 미리 확보한 대조에서도 첫 작업 준비가 24.38ms였다. KV 큰 할당 제거만으로 이 경로는 해결되지 않았다.
- 원래 위치를 쓰는 1.7B P-side SP는 Natural80에서 F1 46.60%에서 46.66%로 변했다. 차이는 +0.06%p, 95% CI [−0.62, +0.63]%p였다. 이 대조도 품질 기준을 통과했다. 실제 Draft 비용을 포함하자 TTFT p95는 14.33초에서 32.01초로 늘었고 Joint Goodput은 6.60에서 1.82 output tok/s로 줄었다. 절대 Decode SLO는 두 Arm 모두 80/80이었다.
- 같은 1.7B 추정기를 쓴 Compact 대조도 전체 비용을 회복하지 못했다. TTFT p95는 14.40초에서 32.12초로 늘었다. F1 차이는 −1.52%p, 95% CI [−7.14, +4.24]%p였다. 두 위치 방식의 온라인 성능은 각각 단일 Start다. 독립 평가 Prompt는 이들 초기 실행의 시작 전 Warm-up에도 사용했다.

D Draft의 판정은 `HOLD_MORE_EVIDENCE`다. 실행과 Fallback은 관측했다. 안전한 준비 완료 및 재사용은 관측하지 못했다. 1.7B 원래 위치 P-side는 `NO_GO_ONLINE_BENEFIT`다. 품질 손실을 줄일 수 있었지만 비용을 회복하지 못했다.

공식 [Speculative Prefill 코드](https://github.com/Jingyu6/speculative_prefill)를 방법 대조로 확인했다. 이번 Qwen3 구현은 [원 논문](https://proceedings.mlr.press/v267/liu25g.html)의 완전 재현이 아니다. D-side에서는 원본 Target KV에 Draft KV를 넣지 않았다. 전달한 것은 Token 선택 결과뿐이다.

[Prepared 품질](../pd_salience_asymmetric_prefill/evidence/sp_prepared_held80_quality.json) · [위치 대조](../pd_salience_asymmetric_prefill/evidence/sp_position_held80_quality.json) · [RULER 세부 표](../pd_salience_asymmetric_prefill/tables/ruler.csv) · [Drafter 작업 단위](../pd_salience_asymmetric_prefill/figures/draft_layer_quanta.png)
