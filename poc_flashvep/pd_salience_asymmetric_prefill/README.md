# Salience-aware Asymmetric Prefill PoC

결론과 상세 보고서는 [최종 보고](../reports/pd_salience_asymmetric_prefill_final_summary.md)에 있다. 본 폴더에는 실행 코드, 설정, 관측 자료와 재생성 도구를 둔다. 이전 PD 연구는 수정하지 않았다.

## 실행 계약

- NVIDIA H100 SXM 80GB 8개, 실측 각 81,559MiB, Driver 570.211.01. GPU Pair 사이 모두 NV18 연결이다. GPU 0–3의 CPU NUMA는 0이고 4–7은 1이다.
- Native: vLLM 0.32.0+cu129, NIXL 1.4.1, PyTorch 2.13.0+cu129. 8B 기본 KV는 GPU당 24GiB, Block128, Max Sequence 64다. APC는 껐다.
- 프로토타입: Transformers 5.19.0 가중치 및 Tokenizer, PyTorch BF16, FA3, CUDA Graph. P는 요청 한 개씩 계산한다. D는 최대 4개 Slot에서 실제 연속 배치를 만든다. 측정된 배치 크기는 각 원자료에 있다.
- Strong Native PD와 Agg는 HTTP Client다. 프로토타입은 내부 Token Delivery 경계다. 서로 다른 Runtime 사이의 차이를 동일 Runtime의 인과 효과로 보지 않는다.
- TTFT는 예정 Arrival부터다. TPOT는 첫 Token 이후 Token 수로 나눈다. TBT는 양의 개별 Token 전달 간격이다. Joint Goodput은 TTFT ≤5,000ms, 모든 양의 간격 ≤34ms, TPOT ≤33ms를 통과한 요청의 Output Token을 측정 기간으로 나눈 값이다. 절대 Decode 95%와 상대 TBT/TPOT 5%는 별도 Gate다.

| Artifact | Revision 또는 SHA256 |
|---|---|
| Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| Qwen3-30B-A3B, 별도 Native | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| LongBench v1 | `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` |
| LongBench Held80 | `9cb701ab5070f9d8e62719fdb2200c0f3af641a337e94de0462c7b5430953703` |
| 독립 Calibration48 | `993b6bff0e44249b11d0cd6e8e0be34d963d116bcdf6d3c018fe9ce066478ac8` |
| RULER Git | `db43f92ff634bbce1c33d1fb15858aec4bba509a` |
| RULER NIAH-Single1 N64 생성 Manifest | `bf5b1fdabaf105177282e196d567f4a595ca3ef1ff5815a803c52f102f815170` |

훈련 데이터나 모델 Tensor를 옮길 필요는 없다. 원본 모델은 지정된 Hugging Face Revision에서 다운로드한다. LongBench 원본 Archive도 같은 Revision을 받는다. Tokenizer의 Hash가 맞아야 한다. 이 작업에서 원본 텐서를 수정하지 않았다.

## 재생성

저장소 Root에서 실행한다. `VENV_PY`는 위 환경의 Python이다. `TARGET`은 로컬 Qwen3-8B Snapshot이다. `LONGBENCH_ARCHIVE`는 고정 Revision의 `data.zip`이다. 아래에서 `RUN_DIR`은 새 디렉터리다.

```bash
xp=poc_flashvep/pd_salience_asymmetric_prefill
mod=poc_flashvep.pd_salience_asymmetric_prefill

"$VENV_PY" -B -m "$mod.rehydrate" --archive "$LONGBENCH_ARCHIVE" --model "$TARGET" \
  --receipt "$xp/evidence/workloads/held80.json" --out "$RUN_DIR/held80.json"
"$VENV_PY" -B -m "$mod.rehydrate" --archive "$LONGBENCH_ARCHIVE" --model "$TARGET" \
  --receipt "$xp/evidence/workloads/calibration48.json" --out "$RUN_DIR/calibration48.json"

"$VENV_PY" -B -m unittest "$mod.test_contract" -v
"$VENV_PY" -B -m "$mod.decode_check" --gpu 4 --model "$TARGET" \
  --manifest "$RUN_DIR/held80.json" --out "$RUN_DIR/graph_check.json"
"$VENV_PY" -B -m "$mod.chain_control" --gpus 4,5 --model "$TARGET" \
  --manifest "$RUN_DIR/held80.json" --out "$RUN_DIR/chain.json"

for start in 1 2 3; do
  "$VENV_PY" -B -m "$mod.online" --model "$TARGET" \
    --manifest "$RUN_DIR/held80.json" --calibration "$RUN_DIR/calibration48.json" \
    --context-capacity 32768 --gpus 0,1 --out "$RUN_DIR/online_strict_cal_r$start" \
    --variants full asym --count 80 --fixed 0 --group-spans 1 --max-groups 8 \
    --lookahead-requests 3 --quantum-layers 2 --span 128 --keep .70 --thin 2 \
    --decode-slots 4 --bg-graph || break
done

"$VENV_PY" -B -m "$mod.native" --model "$TARGET" \
  --manifest "$RUN_DIR/held80.json" --calibration "$RUN_DIR/calibration48.json" \
  --group 4,5 --out "$RUN_DIR/native_pd_strict_cal_r1" --count 80 \
  --natural --scales 1 --fixed 16 --port 32731

"$VENV_PY" -B -m "$mod.analyze" --evidence "$xp/evidence" \
  --manifest "$RUN_DIR/held80.json" --out "$RUN_DIR/tables"
python3 -B -m "$mod.figures" --evidence "$xp/evidence" \
  --tables "$RUN_DIR/tables" --out "$RUN_DIR/figures"
```

GPU 번호는 소유권을 확인하고 지정한다. Native와 후보를 같은 GPU에서 동시에 실행하지 않는다. 예시는 다른 Pair를 사용한다. 같은 Pair에서 조건을 바꿀 때는 측정 사이의 외부 부하를 기록한다. 원자료의 UUID 및 Source Hash를 유지한다.

독립 보정은 평가 요청 ID, Prompt SHA, Context SHA가 모두 겹치지 않는다. 초기 `online_*_natural`의 일부는 평가 Prompt를 시작 전 Warm-up 및 길이 예산 산정에 사용했다. 그 증거는 초기 진단과 기전 확인이다. `online_strict_cal_*`은 보정과 평가를 분리하고 고정 32,768-token 버퍼를 사용한다. 실행 시점에는 이미 도착한 요청만 선택한다.

RULER는 공식 Repository의 고정 Commit에서 `scripts/data/prepare.py --task niah_single_1 --tokenizer_type hf --model_template_type base --num_samples 16 --random_seed 226301`을 사용했다. `--max_seq_length`는 4,096, 8,192, 16,384, 32,768이다. 네 폴더의 `validation.jsonl`을 `ruler_control prepare`로 묶는다. `ruler_control evaluate`는 공식 기준과 같이 Answer Prefix를 포함하고 각 정답 문자열의 포함 여부를 기록한다.

Nsight 원본 바이너리와 SQLite는 실험 서버에 보존했다. Native 원본 Capture의 SHA256은 `95104c599eb5c37b5aa2085a017445d4a57a9a49e2d574ce03846490faf0b004`다. Git에는 압축 Interval CSV, Observer 대조, 주석, Raw Benchmark를 넣었다. 실패 또는 미실행 항목은 [Failure Ledger](evidence/failure_ledger.md)와 각 보고서에 있다.
