# PDV 및 Grammar-aware PD 재현

[종합 보고서](../reports/pdv_grammar_combined_final_summary.md)에서 결과와 남은 조건을 확인한다. 최종 Online 경로는 기존 vLLM 또는 원본 구형 SGLang이다. 새 모델 실행 엔진을 사용하지 않는다.

## 준비

1. BF16 모델을 다시 다운로드한다. 모델 이름은 `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-Math-PRM-7B`, `Qwen/Qwen2.5-7B-Instruct`다.
2. [실행 환경](evidence/raw/environment.json)과 각 `ready.json`의 모델 Revision을 확인한다. 모델이나 캐시를 다른 호스트에서 복사할 필요는 없다.
3. Native 실험에는 CUDA 12.9의 vLLM 0.32.0, Torch 2.13.0, NIXL 1.4.1, XGrammar 0.2.8을 사용한다. Wheel Commit은 `5df63a7203cdb9328d824a27b682e77c7b9928be`다.
4. 비어 있고 사용이 승인된 GPU를 지정한다. 런처는 기존 모델 프로세스를 종료하지 않는다.

```bash
PDV_PY=/path/to/native-vllm/bin/python
PDV_GEN=/path/to/Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
PDV_PRM=/path/to/Qwen2.5-Math-PRM-7B/snapshots/0610740060112df12585d00a1c5f4624d2f59051
PDV_EXP=poc_flashvep/pd_verification_disaggregation
PDV_MOD=poc_flashvep.pd_verification_disaggregation

"$PDV_PY" -B -m "$PDV_MOD.matrix" --suite "$PDV_EXP/screen_3gpu.json" \
  --gpus 0,1,2 --port 24070 --port-stride 8 --model "$PDV_GEN" --prm "$PDV_PRM" \
  --manifest "$PDV_EXP/evidence/raw/pdv/screen32.json" --root /tmp/pdv-screen3-new
"$PDV_PY" -B -m "$PDV_MOD.test_contract"
```

2GPU 탐색에는 `screen_2gpu.json`을 사용한다. 이 설정의 별도 (PD)(V) 대조는 해당 [실행 기록](evidence/raw/pdv/pd_v_prm4096/ready.json)을 사용한다. `confirm_2gpu.json`은 Held64, `confirm_3gpu.json`은 Held128을 사용한다. Native PRM의 최대 입력은 4,096토큰이다. 제한을 임의로 늘리지 않는다.

[SPEX 호환 Patch](spex_public_fork_uvloop_compat.patch)는 공개 Reward Fork에서 `git apply --unidiff-zero`로 적용한다. 정책 및 PRM 모델 Revision, vLLM 0.3.3 환경 및 Router 포트는 각각 [Closed-loop](evidence/raw/pdv/spex_official_driver_safe_ports/) 및 [Open-loop](evidence/raw/pdv/spex_official_open_loop/)의 실행 기록에 있다.

## 지표와 그림

```bash
"$PDV_PY" -B -m "$PDV_MOD.aggregate" --root "$PDV_EXP/evidence/raw" --out /tmp/pdv-tables-new
"$PDV_PY" -B -m "$PDV_MOD.paired" --root "$PDV_EXP/evidence/raw" --out /tmp/pdv-pairs-new.json
python -B -m "$PDV_MOD.figures" --root "$PDV_EXP/evidence/raw" \
  --tables /tmp/pdv-tables-new --out /tmp/pdv-figures-new
```

그림 생성 환경에는 NumPy와 Matplotlib가 필요하다. 원본 로그의 SHA256은 `evidence/raw/index.csv`에 있다. 절대 경로가 달라지면 재계산기는 함께 보존한 `ready.json`을 찾는다.
