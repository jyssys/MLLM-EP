"""Retokenize the existing frozen public ShareGPT session selection for Qwen3."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..pd_sd_composability_discovery.workloads import arrivals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("selected", "pages", "model", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    selected = args.selected.read_bytes()
    page_hashes, conversations = {}, {}
    for path in sorted(args.pages.glob("rows-*.json")):
        data = path.read_bytes()
        page_hashes[path.name] = sha256(data).hexdigest()
        for item in json.loads(data)["rows"]:
            row = item["row"]
            conversations.setdefault(row["id"], row["conversations"])
    role = {"human": "user", "gpt": "assistant", "chatgpt": "assistant", "system": "system"}
    requests = []
    for (row, arrival) in zip(json.loads(selected)["requests"], arrivals(89601)):
        ident = row["source_request_id"]
        session, turn = ident.rsplit("/", 1)
        messages = []
        for message in conversations[session]:
            messages.append({"role": role[message["from"]], "content": message["value"]})
            if messages[-1]["role"] == "user" and sum(m["role"] == "user" for m in messages) == int(turn) + 1:
                break
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tokens = tokenizer(prompt, add_special_tokens=False).input_ids
        requests.append({"request_id": row["request_id"], "source_id": ident, "prompt_token_ids": tokens,
                         "input_tokens": len(tokens), "output_tokens": 512, "arrival_unit_s": arrival})
    payload = {"regime": "public ShareGPT original selected sessions", "nonthinking": True,
               "source_sha256": sha256(selected).hexdigest(), "source_pages": page_hashes, "requests": requests}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(payload, handle, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
