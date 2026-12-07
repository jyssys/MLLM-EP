# 기존 PDV Host 측정 재검증

기존 5개 비율을 Native 원본에서 모두 재현했다. GPU Kernel 비율은 아니다.

| 조합 | 완료 / 제출 | PD (s) | V (s) | 그 외 (s) | 평균 시간에서 계산한 V 비중 | 요청별 V 비중의 평균 |
|---|---:|---:|---:|---:|---:|---:|
| 8B + 7B PRM | 32/32 | 6.047 | 0.685 | 0.427 | 9.568% | 11.804% |
| 8B + ThinkPRM 14B | 16/16 | 3.896 | 137.478 | 0.056 | 97.205% | 97.289% |
| 14B + 7B PRM | 32/32 | 10.069 | 0.653 | 0.793 | 5.667% | 7.124% |
| 14B + ThinkPRM 14B | 16/16 | 6.684 | 85.555 | 0.053 | 92.700% | 92.371% |
| 14B + Llemma Reward 34B | 32/32 | 9.078 | 1.766 | 0.189 | 16.005% | 18.672% |

배치는 모두 2GPU `(PD)(V)`다. 마지막 응답에서 가장 늦게 끝난 부모를 따라 의존 경로를 복원했다. 겹치는 RPC를 분할한 뒤 한 번만 셌다. 해당 경로의 RPC 및 나머지 시간이 원래 Final timestamp와 일치했다. 예를 들어 8B + Scoring PRM에서 전체 RPC 합과 그 합집합의 차이는 요청당 평균 5.101초였다. 전체 RPC 합을 요청 지연으로 해석하면 중복된다.

16개씩의 ThinkPRM 표본에서는 Critique 호출과 Verdict 호출을 분리했다.

| Generator | 노출 Critique RPC 평균 (s) | 노출 Verdict RPC 평균 (s) | Native V 평균 Queue (s/Sequence) | 상한에 도달한 Critique / 영향을 받은 요청 |
|---|---:|---:|---:|---:|
| Qwen3-8B | 110.304 | 27.174 | 9.712, 224 Sequences | 20 / 7 |
| Qwen3-14B | 84.762 | 0.794 | 0.001816, 224 Sequences | 25 / 8 |

RPC 시간은 GPU 계산, 대기 및 Host 통신을 분리한 값이 아니다. Native Queue 분모는 Sequence다. 이를 요청별 임계 경로에서 단순히 빼지 않는다. 8B Pilot의 큰 Verdict 호출 시간과 많은 Native V Queue가 동시에 있었다. 14B 표본에서는 Queue가 작았어도 Critique RPC의 비중이 높았다.

두 ThinkPRM Pilot은 각각 112개 Critique를 생성했다. 출력 중앙값은 Qwen3-8B 조합에서 1,607토큰, Qwen3-14B에서 1,545토큰이었다. 두 조합의 p95는 4,086토큰이었다. 입력은 요청당 평균 7개 후보로 나뉘었다. 세 번의 검증 그룹에 걸쳐 순차 Critique가 반복됐다. 이 작업과 대기가 이전 극단 비율을 설명한다. 낮은 Generator 부하에서 이 비율이 얼마나 바뀌는지는 다른 Search나 Prompt를 함께 바꾼 결과로 식별하지 않는다.

5개 Trace에서 실패 요청을 제외해 비율을 높인 사례는 없었다. 모든 제출 요청이 완료됐다. 다만 표본 자체는 낮은 크기의 Screening이다. 8B ThinkPRM Pilot에는 초기 Worker별 Warm Counter가 없다. 이 표의 행마다 Search 길이와 Offered QPS가 다르다. 이를 동일 조건에서 모델만 바꾼 인과 효과로 해석하지 않는다.

이전 실험은 생성한 Critique를 멈추고 Yes/No를 새 Native 호출로 계산했다. 이 방식 자체는 오류가 아니다. [ThinkPRM 논문 부록 E.1](https://arxiv.org/html/2504.16828v2#A5.SS1)은 최대 8,192토큰까지 Critique를 생성한 후 Yes/No의 확률로 연속 점수를 계산한다. [공개 API 구현](https://github.com/mukhal/ThinkPRM/blob/045b1aed5d72301690a8fc08e846c90b757672c8/prm/thinkprm_api.py)은 Verdict 문구, EOS, 생각 종료 태그를 중지 경계로 사용한다. 검색 모드에는 다음 단계에 대한 별도 경계도 있다. [해당 구현의 기본 Prompt 함수](https://github.com/mukhal/ThinkPRM/blob/045b1aed5d72301690a8fc08e846c90b757672c8/utils/helper.py#L3)는 종료 시점의 모델 카드식 추가 문구를 붙이지 않는다.

[ThinkPRM 모델 카드](https://huggingface.co/launch/ThinkPRM-14B)의 예제는 다른 계약이다. Assistant 접두사를 붙이고, 온도 0과 최대 4,096토큰을 사용한다. 변경한 Stop 문자열 없이 한 번 생성한다. 기존 배포는 4,096토큰 예산과 자체 Stop 규칙을 썼다. 따라서 논문의 8,192토큰 설정이나 모델 카드 예제를 정확히 재현한 것은 아니다. 상한에 도달한 Critique도 별도 강제 판정이 가능했다. 숫자 점수의 유효성과 Critique가 자연 완료했는지는 서로 다른 지표다.

## 같은 이전 후보를 사용한 실행 계약 대조

원래 8B + ThinkPRM-14B Pilot의 검증 후보 24개를 재생했다. 세 Arm은 동일한 문제 및 고정된 후보를 사용했다. 기존 Arm에는 보존한 입력 Token ID를 그대로 넣었다.

| 계약 | 출력 중앙값 (Tokens/candidate) | 그룹 RPC 중앙값 (s) | 검증 판정 / 후보 | Critique 상한 도달 |
|---|---:|---:|---:|---:|
| 기존 프롬프트, 강제 판정 | 1,179 | 27.224 | 24/24 | 0/24 |
| 모델 카드 프롬프트, 강제 판정 | 691 | 19.858 | 24/24 | 1/24 |
| 모델 카드 프롬프트, 자연 판정 | 693 | 19.802 | 23/24 | 1/24 |

이 고정 Replay에서는 모델 카드 접두사를 추가한 두 Arm의 출력이 더 짧았다. 기존 Prompt가 잘못됐다는 뜻은 아니다. 별도 판정 호출을 제거한 뒤 그룹 RPC 중앙값은 거의 바뀌지 않았다. 자연 판정의 출력 길이는 Verdict Token도 포함한다. 이 비교는 한 Native 시작의 8개 후보씩 세 그룹이다. 순서와 Batch의 영향을 배제하지 못했다. 원래 온라인 부하나 정답 정확도를 재현한 결과는 아니다.

이전 원문: [Native Dense 보고서](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_dense_model_characterization_summary.md). 새 측정 장부: `audit/five_raw.json`, `audit/five_raw.csv` 및 `pdvi_think14_contract_s2/v/archived_match.json`.
