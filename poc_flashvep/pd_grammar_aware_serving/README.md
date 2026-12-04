# Grammar-aware PD 재현

Native NIXL PD와 Agg는 같은 Qwen3-8B Revision으로 실행한다. [고정 입력](../pd_verification_disaggregation/evidence/raw/grammar/)에서 `main128.json`과 `mixed128.json`을 사용한다. 실제 데이터는 BFCL과 JSONSchemaBench를 사용한다. 도구는 실행하지 않는다.

## Native 비교

```bash
PDG_PY=/path/to/native-vllm/bin/python
PDG_GEN=/path/to/Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
PDG_RAW=poc_flashvep/pd_verification_disaggregation/evidence/raw
"$PDG_PY" -B -m poc_flashvep.pd_grammar_aware_serving.native_matrix \
  --out /tmp/pdg-mixed-new --gpus 0,1 --port 24010 --starts 3 \
  --model "$PDG_GEN" --manifest "$PDG_RAW/grammar/mixed128.json" --count 128 --qps 12
```

## SGLang Jump-forward

별도 Python 3.10 환경을 사용한다. 원본 커밋은 [110e0066735a](https://github.com/sgl-project/sglang/tree/110e0066735a3bd431c2640ae168fc040d7c0806)다. [제거 PR](https://github.com/sgl-project/sglang/pull/4032)을 참고한다.

1. 위 커밋과 고정된 `sgl-kernel` submodule을 받는다.
2. Torch 2.5.1+cu124와 FlashInfer 0.2.2.post1을 설치한다. vLLM 0.7.2와 XGrammar 0.1.17을 설치한다.
3. `sgl-kernel 0.0.3.post6`을 소스로 빌드한다. 이 H100은 CUDA 12.8의 cuBLAS를 서버 프로세스에서만 먼저 불러왔다.
4. [관측 Patch](sglang_native_jump_probe.patch)를 `git apply --unidiff-zero`로 적용한다. `PDV_LOG_NATIVE_JUMP=1`은 진단에만 설정한다. [16·32바이트 대조 Patch](sglang_min_jump_bytes_probe.patch)는 별도로 적용한다.
5. Qwen2.5-7B-Instruct Revision `a09a35458c702b33eeacc393d103063234e8bc28`을 받는다.
6. [실행 기록](../pd_verification_disaggregation/evidence/raw/grammar/)의 `client_receipt.json`과 `ready.json`에서 정확한 옵션을 확인한다.

같은 빌드에서 점프를 껐다 켠다. 그 비교에서는 두 Arm 모두 Overlap Scheduler를 끈다. 기본 Overlap Scheduler의 결과는 별도 Arm으로 둔다. 진행 창에서 Logger를 켠 수치와 끈 수치를 합치지 않는다.
