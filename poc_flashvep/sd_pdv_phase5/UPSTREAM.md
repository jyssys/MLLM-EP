# Phase V 외부 기준선 감사

공식 재현, 동일 Runtime 이식, 배치만 같은 대조를 구분한다. 공식 구현에서 관측한 결과를 Qwen3-8B + EAGLE3/DFlash의 동일 GPU 성능으로 사용하지 않는다.

| 연구 | 고정 코드와 라이선스 | 공개 구현의 실행 범위 | 동일 vLLM에서 비교하는 기능 |
|---|---|---|---|
| [MineDraft](https://proceedings.mlr.press/v306/tang26w.html) | [272c8556797495fe9c9f6a3008337bcd5cc2d031](https://github.com/electron-shaders/MineDraft/tree/272c8556797495fe9c9f6a3008337bcd5cc2d031), MIT | vLLM 0.9.2 V0, PyTorch 2.7.0, 문서의 시험 환경 CUDA 12.8. 공개 스크립트는 Qwen3 독립 Draft와 Llama 계열을 포함한다. 대표 병렬 배치는 Target TP4 + D1, 총 5 GPU다. | 두 코호트의 준비 상태를 추적한다. 한 요청은 같은 라운드의 검증을 기다린다. 다른 요청의 Draft와 Verify를 겹칠 수 있다. Target KV와 Draft KV는 각 소유자가 유지한다. TETRIS와 V0 Batch Manager 전체를 이식하지 않았다. |
| [StarSD](https://arxiv.org/abs/2601.21622) | [3a661436ca123c273d983e2963e70b9c3dabc837](https://github.com/NICE-HKU/StarSD/tree/3a661436ca123c273d983e2963e70b9c3dabc837), 고정 트리에서 LICENSE/NOTICE 미발견 | PyTorch 2.7.1, Transformers 4.53.3, FastChat 0.2.36. 공개 예제는 FP16 Vicuna-7B와 EAGLE이다. 코드는 한 Draft 프로세스를 여러 독립 Target에 연결한다. 공개 Target은 한 번에 한 시퀀스를 생성한다. | Target별 사설 KV와 전역 FIFO를 대조한다. Target 간 요청을 한 Draft Forward에 합치는 기능은 Phase V의 별도 확장이다. StarSD의 적응형 깊이와 RL 정책은 이식하지 않았다. |
| [SwiftSpec](https://arxiv.org/abs/2506.11309) | [d1697270050fb184d0b270f83592d30523ae64a0](https://github.com/ByteDance-Seed/SwiftSpec/tree/d1697270050fb184d0b270f83592d30523ae64a0), Apache-2.0 및 NOTICE | TinyChat/LLM-AWQ, Python 3.10, CUDA 12.4, PyTorch 2.5.1, FlashAttention 2.7.3 및 별도 AWQ 커널. Qwen2, Llama 및 지원된 distillation 모델을 대상으로 한다. 배치 분리 모드에서 전체 rank 수는 Target TP와 Draft TP의 합이다. | 공개 코드는 비동기 Tree 생성, Tree-aware KV, 퓨전 커널을 사용한다. 공개 단일 사용자 데모와 벤치마크를 확인했다. 동일 Qwen3 Runtime의 다중 요청 Open-loop 경로는 확인하지 않았다. SwiftSpec의 커널과 Tree 알고리즘을 Phase V에 이식하지 않았다. |

## 비교할 때 유지할 경계

- MineDraft의 공개 예제에는 GPU 수가 다른 비교가 있다. Phase V는 전용 Draft까지 포함하여 같은 물리 GPU 수의 대조만 승격에 사용한다. 두 코호트 이식은 원본 전체의 재현이 아니다.
- StarSD의 공개 `get_next_inference_task`는 다음 Target 작업 하나를 꺼낸다. `_inference_loop`는 그 작업의 Draft 상태로 실행한다. 여러 Target이 연결된다는 사실은 단일 Forward에서 요청이 합쳐진다는 뜻이 아니다.
- SwiftSpec의 단일 시퀀스 속도는 Open-loop SLO goodput이 아니다. 지원 모델, 정밀도, 커널과 TP 구성이 다르다.
- [NebulaSD](https://arxiv.org/abs/2609.29364)와 [vLLM 분리 SD RFC](https://github.com/vllm-project/vllm/issues/42109)는 공유 Worker 설계의 참고다. 이번 평가의 실행 기준선에 포함하지 않는다.

원본 코드 감사 경로와 실제 실행 결과는 최종 보고서에 구분하여 정리한다.

## MineDraft 실행 경계

고정 커밋과 vLLM 0.9.2의 `MQLLMEngineClient`를 사용했다. 이 경로는 실제 Open-loop 요청을 받는다. HTTP Endpoint 재현은 아니다.

- 원본의 GPU 선택자는 숫자만 허용했다. UUID로 시작한 첫 실행은 실패했다. PCI 순서의 숫자 선택자로 다시 실행했다.
- 수정하지 않은 MineDraft 경로는 64건 중 0건을 완료했다. Target의 slot mapping에서 KV block table 인덱스 오류가 발생했다. 같은 실행의 AR DP2와 표준 SD DP2는 각각 64/64건을 완료했다.
- 기존 Phase II의 2줄 MQ 호환 수정과 등록된 KV 설정을 재사용했다. 수정한 비교에서는 세 방식 모두 64/64건을 완료했다. MineDraft는 1/64건, 표준 SD DP2는 6/64건, AR DP2는 57/64건이 SLO를 충족했다. 이 비교는 2 GPU, Qwen3-8B와 독립 Qwen3-0.6B, K5, 4K/256, 1.35 req/s다. 원본 실행의 결과와 직접 차이를 계산하지 않는다. Warm-up 요청 수와 KV 설정도 달라졌다.
- TETRIS는 비활성화했다. 이 결과를 MineDraft 전체 또는 Phase V의 EAGLE3/DFlash 배치와 비교하지 않는다.
- 호환 경로에서 AR과 전체 출력 토큰열이 일치한 요청은 MineDraft 28/64건, 표준 SD 27/64건이었다. 완료 수와 별개의 결과다. 이 구형 Runtime의 결과는 정식 기준선 순위에 넣지 않았다.

Raw: `runs/official_minedraft_openloop_r1/`, `runs/official_minedraft_compat_openloop/`. 호환 변경의 SHA-256은 `reference_invocation.json`에 있다.

## StarSD 실행 경계

고정 커밋의 Vicuna-7B와 EAGLE 예제를 GPU 5–7에서 실행했다. Draft 서버 하나에 독립 Target 두 개를 연결했다. 두 Target은 각각 한 시퀀스를 생성했다. 출력은 33토큰과 35토큰이었다. 2/2가 완료됐다.

공개 예제는 Draft 체크포인트에서 Tokenizer를 찾지 못했다. 호환되는 Vicuna Tokenizer와 고정 로컬 Embedding 경로를 지정했다. 환경 의존성을 별도로 보충했다. 마지막 연결 오류는 실험 Harness가 숫자 Loopback 주소와 문자 `localhost`를 다르게 처리한 문제였다. 두 값을 같은 Loopback 주소로 제한한 뒤 실행했다.

두 클라이언트의 Host 실행 구간은 1.279초 겹쳤다. 이는 물리 Kernel 겹침의 증거가 아니다. 하나의 Draft Forward에 두 Target의 요청이 합류했다는 증거도 아니다. 이 결과는 공개 데모의 다중 클라이언트 연결과 생성만 확인한다. 정식 Open-loop SLO 순위에 포함하지 않는다.

Raw: `runs/official_starsd_two_clients_r5/`. 고정 코드와 호환 변경의 SHA-256은 `reference_invocation.json`에 있다. 첫 실패들도 보존했다.

## SwiftSpec 설치 확인

격리한 Python 3.12 및 PyTorch 2.7.0+cu126 환경에서 공식 loader를 불러왔다. 첫 시도에서는 `accelerate`가 없었다. 이미 준비한 격리 의존성 경로를 포함한 두 번째 시도에서는 `awq_inference_engine`이 없었다. 이 모듈은 공식 custom CUDA 커널이다.

이 환경은 논문의 Python 3.10/CUDA 12.4 실행 환경이 아니다. 커널 빌드와 호환 체크포인트 변환은 완료하지 않았다. 따라서 판정은 `REFERENCE_ONLY`다. SwiftSpec GPU 지연 또는 SLO goodput은 측정하지 않았다.
