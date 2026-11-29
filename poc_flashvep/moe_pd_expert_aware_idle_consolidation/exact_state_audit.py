"""Check exact reusable Expert inputs in independently captured original prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def tensors(path):
    data = path.read_bytes()
    header_size, = struct.unpack_from("<Q", data, 0)
    payload = 8 + header_size
    directory = json.loads(data[8:payload])

    def view(name, dtype):
        tensor = directory[name]
        offset, limit = tensor["data_offsets"]
        return np.frombuffer(data[payload + offset:payload + limit], dtype=dtype).reshape(tensor["shape"])

    if directory["activation"]["dtype"] != "BF16":
        raise ValueError("Need original BF16 activations")
    # The unsigned words preserve every BF16 bit.
    activations = view("activation", "<u2")
    id_type = {"I32": "<i4", "I64": "<i8"}[directory["topk_ids"]["dtype"]]
    return activations, view("topk_ids", id_type), hashlib.sha256(data).hexdigest()


def analyze(directory, corpus):
    contents = json.loads((directory / "manifest.json").read_text())
    entries = [row for row in contents["captures"] if row["context"] == row["query_rows"] == 16384]
    if len(entries) != 2 or len({record["prompt_SHA256"] for record in entries}) != 2:
        raise ValueError("Expected two distinct original model captures with matching geometry")
    pair = [tensors(directory / entry["tensor_file"]) for entry in entries]
    lengths = {len(activation) for activation, _, _ in pair}
    if lengths != {16384} or any(digest != record["tensor_SHA256"]
                                  for (_, _, digest), record in zip(pair, entries, strict=True)):
        raise ValueError("Mismatched original Tensor capture")

    prompts = []
    for entry in entries:
        requests = json.loads((corpus / entry["workload"]).read_text())["requests"]
        row = next(row for row in requests if row["request_id"] == entry["request_id"])
        if row["input_sha256"] != entry["prompt_SHA256"]:
            raise ValueError("Capture and source Prompt mismatch")
        prompts.append(row["prompt_token_ids"][:16384])
    common = next((index for index, (left, right) in enumerate(zip(*prompts, strict=True)) if left != right),
                  len(prompts[0]))
    activations = [item[0][common:] for item in pair]
    ids = [np.sort(item[1][common:], axis=-1) for item in pair]
    same_tokens = np.array(prompts[0][common:]) == np.array(prompts[1][common:])
    same_routes = np.all(ids[0] == ids[1], axis=-1)
    same_activation = np.all(activations[0] == activations[1], axis=-1)
    bf16_keys = [{hashlib.blake2b(row, digest_size=24).digest() for row in activation}
                 for activation in activations]
    exact = bf16_keys[0] & bf16_keys[1]
    return {
        "evidence": "TRACE_ANALYSIS", "scope": "first layer only, archived original weight/FA3 captures",
        "same_context_tokens_excluded": common, "remaining_rows_per_request": len(same_tokens),
        "same_token_id_at_same_position": int(same_tokens.sum()),
        "same_topk_set_at_same_position": int(same_routes.sum()),
        "exact_same_position_expert_input": int(same_activation.sum()),
        "shared_activation_hashes_after_prefix_at_any_positions": len(exact),
        "distinct_activations_after_prefix": list(map(len, bf16_keys)),
        "capture_receipts": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.captures, args.corpus), indent=2) + "\n")


if __name__ == "__main__":
    main()
