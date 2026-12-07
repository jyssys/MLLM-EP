# Verifier 품질과 비용

## 새로운 고정 ProcessBench 대조

ProcessBench OlympiadBench에서 이전에 쓰지 않은 고유 문제 196개를 사용했다. 같은 문제의 한 경로를 모든 Arm에 사용했다. 별도 개발 문제 24개에 대한 결과는 이 표에 넣지 않았다. 점수 검증과 End-to-end 최종 정답은 서로 다른 실험이다.

| 계약 | 유효 판정 | 첫 오류 위치 정답 | Critique 상한 | 전체 Wave 합계 (s) | 유효 판정만의 AUROC / F1 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Math-PRM-7B STEP | 196/196 | 136/196 | 해당 없음 | 5.684 | 0.947 / 0.863 |
| ThinkPRM-1.5B 자연 판정, 4,096 토큰 | 190/196 | 100/196 | 2/196 | 148.127 | 0.855 / 0.709 |
| ThinkPRM-1.5B 자연 판정, 2,048 토큰 | 179/196 | 96/196 | 15/196 | 121.584 | 0.854 / 0.720 |
| ThinkPRM-7B 자연 판정, 4,096 토큰 | 104/196 | 63/196 | 2/196 | 335.457 | 0.799 / 0.789 |
| ThinkPRM-14B 자연 판정, 4,096 토큰 | 196/196 | 116/196 | 0/196 | 539.836 | 0.852 / 0.766 |
| ThinkPRM-14B 자연 판정, 2,048 토큰 | 188/196 | 114/196 | 8/196 | 503.322 | 0.868 / 0.764 |

같은 고유 문제의 첫 오류 정확도 차이를 Bootstrap으로 분석했다. 4,096토큰 ThinkPRM은 Scoring PRM보다 18.37%p 낮았다. Paired 95% CI는 [−27.04, −9.18]%p다. 2,048토큰 ThinkPRM은 4,096토큰 ThinkPRM보다 2.04%p 낮았다. Paired 95% CI는 [−5.10, +1.02]%p다. 더 작은 상한의 비열등성 하한 −3%p를 충족하지 못했다. 유효 판정은 11건 줄었다.

위 Paired 차이는 1.5B 모델의 대조다. 14B 자연 4,096토큰은 같은 Scoring PRM보다 첫 오류 정확도가 10.20%p 낮았다. Paired 95% CI는 [−18.88, −1.02]%p다. 14B의 2,048토큰 설정은 4,096토큰보다 1.02%p 낮았다. Paired 95% CI는 [−3.57, +1.53]%p다. 비열등성 경계를 확인하지 못했다. 14B의 두 출력 중앙값은 각각 781.0 및 781.5토큰이다. 원래 14B Online 추적보다 짧았다. Fixed ProcessBench와 이전 두 호출의 TTS 추적은 모델 외 조건도 달라 실행 계약 하나의 인과 효과로 해석하지 않는다.

7B의 같은 Scoring PRM 대비 첫 오류 정확도 차이는 −37.24%p다. Paired 95% CI는 [−45.92, −27.55]%p다. 194/196건은 자연 EOS로 종료했다. 유효 판정은 104/196건뿐이었다. 상한 도달 두 건만으로 판정 누락을 설명할 수 없다. 이 결과는 정해진 자연 판정과 파서에 한정된다. 7B의 다른 판정 계약이나 Live TTS 품질을 대신하지 않는다. 원본은 `pdvi_think7_process_held_s1`이다. 비교는 `review/think7_process196_paired_1952.json`에 있다.

생성형 모델에서는 첫 오류 위치를 파싱하더라도 전체 Verdict가 없을 수 있다. 첫 오류 정답의 분모는 196건이다. AUROC와 F1의 분모는 유효 판정을 낸 건이다. 후자의 다른 분모가 유리한 비교라고 가정하지 않는다. 위 초 단위는 8개씩 낸 Native RPC Wave의 벽시계 시간이다. V의 물리 GPU 시간은 아니다.

## 자연 종료의 저비용 후보

같은 24개 개발 경로에서 ThinkPRM-14B 자연 판정은 64, 128 및 256토큰 상한 각각에서 유효 판정이 0/24건이었다. 512토큰에서 9/24건이었다. 1,024토큰에서 20/24건이었다. 2,048 및 4,096토큰에서 각각 24/24건이었다. 이 결과로 실제 최종 답변 품질을 보장하지 않는다.

공개 GenPRM-1.5B의 모델 카드 방식도 Native에서 점검했다. 2,048토큰 상한에서 판정을 낸 경로는 20/24건이다. 마지막으로 평가한 Step의 정답은 15/24건이다. 8,192토큰 상한에서는 각각 21/24건과 16/24건이다. 2,048토큰의 출력 중앙값은 400.5토큰이었다. 이 Arm은 오류 직전까지의 경로 또는 정답 경로의 마지막 첨부 Step을 평가했다. 전체 경로에서 최초 오류를 찾는 공식 전체 실행과 다르다. [공식 GenPRM 구현](https://github.com/RyanLiu112/GenPRM/blob/a08da3f6b636be370e0d53f9bdbdc455cdece939/src/prm_evaluation/genprm_inference.py)의 생성 코드는 실행하지 않았다.

## 추가 공개 모델과 알고리즘 확인

[R-PRM-7B-DPO](https://huggingface.co/kevinpro/R-PRM-7B-DPO/tree/4863973e4bdc2ad4938ca8958bc3569a29f46c96)의 가중치를 고정했다. [공개 판정 구현](https://github.com/NJUNLP/R-PRM/blob/e3dd60563264eb250fbe1322956de1df2a991574/src/evaluate/GenPRM/evaluate-PRM-CoT.py)은 Step별 설명 뒤 Yes/No 점수를 계산한다. 본 Native Screening은 Step별 설명을 한 번만 생성한다. 공식 여러 설명의 평균을 사용한 결과와 다르다.

다른 설정을 강제하지 않고 [Checkpoint의 4,096토큰 문맥](https://huggingface.co/kevinpro/R-PRM-7B-DPO/blob/4863973e4bdc2ad4938ca8958bc3569a29f46c96/config.json)을 사용했다. 실제 Step 입력 166개의 길이는 542–2,584토큰이었다. 완전한 Prefix와 후속 판정을 보존하도록 Critique 상한을 1,024토큰으로 고정했다. 첫 오류 정답은 R-PRM 15/24건, Scoring PRM 18/24건이었다. 모두 유효 점수 24/24건을 반환했다. Paired 차이는 −12.50%p [95% CI −37.50, +12.50]%p였다.

R-PRM의 Step 출력 중앙값은 679토큰이었다. 21/166개 Critique가 상한에 도달했다. 같은 Fixed Panel의 Wall 합계는 R-PRM 102.538초, Scoring PRM 0.624초였다. 요청 수와 Wave 계약은 다르다. 장치 수요 비율이나 Live TTS 결과가 아니다. 이 제한적인 1회 설명 정책을 적격 후보로 승격하지 않았다. 원본은 `pdvi_rprm_contract_s3`이다. 같은 문제의 점수 비교는 `review/rprm_single_step_fixed24_1959.json`에 있다.

[E-GRM](https://aclanthology.org/2026.findings-acl.1167/)은 불확실할 때만 긴 생성 검증을 사용한다. 학습한 작은 Scorer를 포함한다. [CePRM](https://aclanthology.org/2026.findings-emnlp.1923/)은 4B 기반의 생성형 Step 오류 검출을 보고한다. 공식 논문과 Hugging Face 검색에서는 해당 실행 가중치를 확인하지 못했다. 둘 다 `NOT_RUN`이다. [ThinkPRM의 Short-CoT 학습 대조](https://openreview.net/pdf?id=FPVCb0WMuN#page=10)도 기본 가중치의 출력 제한과 다르다. 별도 공개 가중치가 확인되지 않은 대조는 재현 성공으로 기록하지 않는다.

## Native 최종 정답 개발 대조

Qwen3-8B + ThinkPRM-1.5B의 자연 BoN2에서 32개 개발 문제의 V 노출 비중은 51.25%였다. 별도 64개 개발 문제에서는 49.60%였다. 각각 31/32건과 52/64건만 검증을 완료했다. 64개 대조에서는 유효 판정이 없는 후보 14개 중 13개가 4,096토큰 상한에 도달했다.

같은 64개 문제에서 CoT는 47/64개, Self-Consistency 2는 46/64개, ThinkPRM BoN2는 45/64개를 맞혔다. ThinkPRM과 Self-Consistency의 차이는 −1.56%p다. Paired 95% CI는 [−7.81, +4.69]%p다. 2,048토큰 BoN2는 44/64개를 맞혔다. 정상 검증 완료는 43/64건이었다. 두 짧은 상한의 지연만으로 적격 TTS 정책을 판정하지 않는다.

## 자연 종료 4,096토큰의 독립 최종 정답 대조

개발 문제와 겹치지 않는 MATH 계열 문제 256개를 사용했다. Qwen3-8B와 ThinkPRM-1.5B를 2GPU `(PD)(V)`에 배치했다. 같은 0.38 req/s 도착 추적을 모든 Arm에 사용했다. 네 Arm 모두 준비 및 측정 중 JIT 기준을 통과했다.

| 정책 | 최종 정답 | Final p95 | 30초 내 유효 검증 | V Host 노출 비중 |
|---|---:|---:|---:|---:|
| CoT | 192/256 | 10.585 s | 해당 없음 | 해당 없음 |
| Self-Consistency 2 | 194/256 | 10.802 s | 해당 없음 | 해당 없음 |
| 7B Scoring PRM BoN2 | 196/256 | 10.924 s | 256/256 | 1.38% |
| ThinkPRM-1.5B 자연 BoN2 | 193/256 | 21.041 s | 222/256 | 49.33% |

ThinkPRM의 95% Paired CI 하한은 CoT 대비 −2.73%p, Self-Consistency 대비 −3.52%p, Scoring PRM 대비 −3.52%p였다. 차이는 각각 +0.39%p [−2.73, +3.91], −0.39%p [−3.52, +2.73], −1.17%p [−3.52, +1.17]이다. CoT와의 비열등성만 충족했다. 사전 계약은 두 강한 대조 및 검증 완료 기준을 모두 요구한다. 자연 종료 정책은 그 계약을 충족하지 못했다.

취득한 Critique 토큰 수의 중앙값은 1,358이었다. 512개 검증 후보 중 40개가 상한에 닿았다. Critique 토큰 수가 기록된 후보는 510개였다. 30초 적격 정답은 ThinkPRM 182/256건, Scoring PRM 196/256건이었다. 같은 문제에서 비용은 늘었고 품질 이득은 확인되지 않았다. 모두 검증 성공과 실패를 포함한 결과다.

이 결과는 자연 판정 계약에만 해당한다. 공개 API처럼 의미 있는 종료 경계에서 멈춘 뒤 Yes/No 점수를 계산하는 계약과는 다르다. 두 계약의 품질 및 상한 도달률을 별도로 검증한다.

## 공개 API 계약의 비용 변경

자연 종료 평가와 겹치지 않는 고유 문제 256개를 사용했다. Qwen3-8B + ThinkPRM-1.5B, 2GPU PD/V, BoN2, 0.38 req/s다. 공개 API의 종료 및 점수 계산 규칙을 고정했다. 이 비교에서 바뀐 변수는 Critique 상한이다.

| 상한 | 최종 정답 | Final p95 | 30초 유효 검증 | 30초 정답 | Host V | 상한에 닿은 후보 |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 | 196/256 | 30.921 s | 231/256 | 191/256 | 56.87% | 39/512 |
| 2,048 | 191/256 | 15.724 s | 256/256 | 191/256 | 43.79% | 164/512 |

두 Arm 모두 256/256 요청에 점수를 반환했다. Think 경계에서 멈춘 후보는 471/512건과 344/512건이었다. 점수를 반환한 뒤에도 이전 Critique가 상한에 닿았을 수 있다.

더 짧은 상한에서 Final p95는 약 49.15% 줄었다. 30초 적격 정답 수는 동일했다. Drain을 포함한 정답 Verified Goodput은 0.27979→0.28058 답/s였다. 정확도 차이는 −1.95%p [95% CI −4.69, +0.78]%p였다. 2,048토큰의 비열등성은 8,192토큰을 기준으로도 충족하지 않았다. 따라서 지연 감소만으로 적격 알고리즘 최적화가 되지 않는다.

이 결과는 두 Critique 상한의 직접 비교다. 같은 새 문제의 CoT, Self-Consistency 및 Scoring PRM 대조와 별도로 판정한다.

### 같은 256개 문제의 강한 기준선

| 정책 | 최종 정답 | Final p95 | 30초 검증 완료 | 30초 정답 Verified Goodput |
|---|---:|---:|---:|---:|
| CoT | 195/256 | 10.566 s | 해당 없음 | 해당 없음 |
| Self-Consistency 2 | 194/256 | 10.797 s | 해당 없음 | 해당 없음 |
| 7B Scoring PRM BoN2 | 197/256 | 10.914 s | 256/256 | 0.29168 답/s |
| ThinkPRM-1.5B BoN2, 공개 API 8,192 | 196/256 | 30.921 s | 231/256 | 0.27979 답/s |
| ThinkPRM-1.5B BoN2, 공개 API 2,048 | 191/256 | 15.724 s | 256/256 | 0.28058 답/s |

8,192토큰의 정확도는 CoT 및 Self-Consistency에 비열등했다. Self-Consistency 대비 차이는 +0.78%p [95% CI −1.95, +3.52]%p다. Scoring PRM 대비 차이는 −0.39%p [−3.13, +2.34]%p다. 하한이 사전에 고정한 −3%p 미만이었다.

반대 방향에서는 Scoring PRM이 8,192토큰 ThinkPRM에 비열등했다. Paired 차이는 +0.39%p [−2.34, +3.13]%p다. Scoring PRM의 검증 완료는 25건 더 많았고 p95는 20.007초 짧았다. ThinkPRM 2,048토큰은 Scoring PRM 대비 −2.34%p [−5.47, +0.78]%p였다. 이 조건에서는 더 비싼 ThinkPRM을 선택할 근거를 확인하지 못했다. 다른 문제 및 모델에서 항상 지배된다고 일반화하지 않는다.

모든 Arm에서 준비 및 측정 중 JIT 기준을 충족했다. 같은 문제 및 도착 Trace의 검증 정책 비교다. 검증 모델, 정책, 물리 GPU 집합이 다른 Arm의 지연 차이를 배치의 인과 효과로 해석하지 않는다. 최종 비교는 `review/think15_api_quality_vs_all_1951.json`에 있다.

## 물리 Intermediate-low를 보인 Beam8 정책의 독립 품질 확인

Qwen3-8B + Scoring PRM 7B의 PD/V, 1.65 req/s다. 별도로 봉인한 어려운 MATH 256문제를 사용했다. TP1과 토큰 상한을 유지했다. 모두 같은 2GPU를 예약했다. CoT와 Self-Consistency는 V를 사용하지 않았다. 후보 수가 바뀌면 실제 G 및 V 작업도 달라진다.

| 정책 | 정답 | Final p95 (s) | 30초 완료 / 제출 | G 출력 토큰/요청 | V 입력 토큰/요청 |
|---|---:|---:|---:|---:|---:|
| CoT | 149/256 | 7.689 | 256/256 | 706.0 | 0 |
| Self-Consistency 8 | 174/256 | 57.809 | 103/256 | 5,646.9 | 0 |
| Scoring PRM BoN8 | 162/256 | 56.142 | 108/256 | 5,657.5 | 6,643.7 |
| Scoring PRM Beam8, 간격 1 | 164/256 | 14.857 | 256/256 | 2,165.5 | 14,492.4 |

CoT 대비 Beam8은 +5.86%p 더 맞혔다. Paired 95% CI는 [+1.56, +10.16]%p다. Verify가 포함된 Search가 단일 CoT보다 정확했고 모든 요청을 30초 안에 검증했다. CoT보다 더 많은 G 계산도 사용했다. 검증 모델만의 인과 효과로 해석하지 않는다.

Self-Consistency 8 대비 차이는 −3.91%p [95% CI −7.81, −0.39]%p였다. Scoring BoN8 대비 차이는 +0.78%p [−3.91, +5.47]%p였다. 사전 기준의 두 강한 대조에 비열등성을 입증하지 못했다. 두 대조는 같은 PD/V 자원 배치에서 Beam8보다 더 많은 G 토큰을 생성했고 30초 통과율도 낮았다. 대체 Search를 다른 적정 배치에 두면 같은 지연이 나온다고 가정하지 않는다.

이 패널의 Beam8 Host V 비중은 9.96%다. 별도의 Native 장치 계측과 같은 정책이다. 새 패널의 물리 GPU 비중은 미측정이다. 독립 패널에서 단일 CoT보다 정확한 실제 TTS라는 근거가 있다. 강한 TTS에 대한 품질 보존과 새 패널의 물리 수요를 동시에 입증하지는 못했다. 원본은 `pdvi_m1_physical_region_quality_s1`이다. 비교는 `review/physical_region_quality_2032.json`에 있다.

## 재현 근거

외부 실행 루트 `/home/esjung/external/pdv-intermediate-verification-20261207`의 `pdvi_prm_process_held_s1`, `pdvi_think15_process_held_s1`, `pdvi_think15_qual_cal_s1` 및 `pdvi_genprm15_contract_s1`에 원본과 모델 Revision이 있다. `workloads/process_olymp_receipt.json`에 문제 분할 지문이 있다. 최종 정답의 고정 프로토콜은 `design/think15_finalquality_protocol.json`이다. 새 원본은 `pdvi_think15_finalquality_s1` 및 `pdvi_prm_finalquality_s1`에 있다. 비교 결과는 `review/think15_natural256_held_selection.json`이다.

공개 API의 평가 계획은 `design/think15_api_held_quality_protocol.json` 및 `design/think15_api_secondary_cap_protocol.json`이다. 모델을 맞춘 실제 두 Arm은 `pdvi_think15_api_quality_s1` 및 `pdvi_think15_api_short_quality_s1`이다. 비용 변경의 비교 결과는 `review/think15_api_held_pair_1902.json`이다.
