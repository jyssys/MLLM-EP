# Verifier 품질과 비용

## 새로운 고정 ProcessBench 대조

ProcessBench OlympiadBench에서 이전에 쓰지 않은 고유 문제 196개를 사용했다. 같은 문제의 한 경로를 모든 Arm에 사용했다. 별도 개발 문제 24개에 대한 결과는 이 표에 넣지 않았다. 점수 검증과 End-to-end 최종 정답은 서로 다른 실험이다.

| 계약 | 유효 판정 | 첫 오류 위치 정답 | Critique 상한 | 전체 Wave 합계 (s) | 유효 판정만의 AUROC / F1 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Math-PRM-7B STEP | 196/196 | 136/196 | 해당 없음 | 5.684 | 0.947 / 0.863 |
| ThinkPRM-1.5B 자연 판정, 4,096 토큰 | 190/196 | 100/196 | 2/196 | 148.127 | 0.855 / 0.709 |
| ThinkPRM-1.5B 자연 판정, 2,048 토큰 | 179/196 | 96/196 | 15/196 | 121.584 | 0.854 / 0.720 |

같은 고유 문제의 첫 오류 정확도 차이를 Bootstrap으로 분석했다. 4,096토큰 ThinkPRM은 Scoring PRM보다 18.37%p 낮았다. Paired 95% CI는 [−27.04, −9.18]%p다. 2,048토큰 ThinkPRM은 4,096토큰 ThinkPRM보다 2.04%p 낮았다. Paired 95% CI는 [−5.10, +1.02]%p다. 더 작은 상한의 비열등성 하한 −3%p를 충족하지 못했다. 유효 판정은 11건 줄었다.

생성형 모델에서는 첫 오류 위치를 파싱하더라도 전체 Verdict가 없을 수 있다. 첫 오류 정답의 분모는 196건이다. AUROC와 F1의 분모는 유효 판정을 낸 건이다. 후자의 다른 분모가 유리한 비교라고 가정하지 않는다. 위 초 단위는 8개씩 낸 Native RPC Wave의 벽시계 시간이다. V의 물리 GPU 시간은 아니다.

## 자연 종료의 저비용 후보

같은 24개 개발 경로에서 ThinkPRM-14B 자연 판정은 64, 128 및 256토큰 상한 각각에서 유효 판정이 0/24건이었다. 512토큰에서 9/24건이었다. 1,024토큰에서 20/24건이었다. 2,048 및 4,096토큰에서 각각 24/24건이었다. 이 결과로 실제 최종 답변 품질을 보장하지 않는다.

공개 GenPRM-1.5B의 모델 카드 방식도 Native에서 점검했다. 2,048토큰 상한에서 판정을 낸 경로는 20/24건이다. 마지막으로 평가한 Step의 정답은 15/24건이다. 8,192토큰 상한에서는 각각 21/24건과 16/24건이다. 2,048토큰의 출력 중앙값은 400.5토큰이었다. 이 Arm은 오류 직전까지의 경로 또는 정답 경로의 마지막 첨부 Step을 평가했다. 전체 경로에서 최초 오류를 찾는 공식 전체 실행과 다르다. [공식 GenPRM 구현](https://github.com/RyanLiu112/GenPRM/blob/a08da3f6b636be370e0d53f9bdbdc455cdece939/src/prm_evaluation/genprm_inference.py)의 생성 코드는 실행하지 않았다.

## Native 최종 정답 개발 대조

Qwen3-8B + ThinkPRM-1.5B의 자연 BoN2에서 32개 개발 문제의 V 노출 비중은 51.25%였다. 별도 64개 개발 문제에서는 49.60%였다. 각각 31/32건과 52/64건만 검증을 완료했다. 64개 대조에서는 유효 판정이 없는 후보 14개 중 13개가 4,096토큰 상한에 도달했다.

같은 64개 문제에서 CoT는 47/64개, Self-Consistency 2는 46/64개, ThinkPRM BoN2는 45/64개를 맞혔다. ThinkPRM과 Self-Consistency의 차이는 −1.56%p다. Paired 95% CI는 [−7.81, +4.69]%p다. 2,048토큰 BoN2는 44/64개를 맞혔다. 정상 검증 완료는 43/64건이었다. 두 짧은 상한의 지연만으로 적격 TTS 정책을 판정하지 않는다.

## 재현 근거

외부 실행 루트 `/home/esjung/external/pdv-intermediate-verification-20261207`의 `pdvi_prm_process_held_s1`, `pdvi_think15_process_held_s1`, `pdvi_think15_qual_cal_s1` 및 `pdvi_genprm15_contract_s1`에 원본과 모델 Revision이 있다. `workloads/process_olymp_receipt.json`에 문제 분할 지문이 있다.
