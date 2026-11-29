"""Physically screen image-only EPD with full, reduced-image and text drafters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
import time

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from .physical_spec import cache_for, copy_cache, decode, load_model, measured, parameter_bytes, prefill, propose, reserved_bytes


TARGET_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def read_images(row):
    images = []
    for media in row["images"]:
        path = Path(media["path"])
        with path.open("rb") as source:
            if sha256(source.read()).hexdigest() != media["SHA256"]:
                raise ValueError(f"Image hash differs for {path.name}")
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    if len(images) != row["image_count"] or len(images) != row["prompt"].count(IMAGE_PLACEHOLDER):
        raise ValueError("Image order or placeholder ownership is inconsistent")
    return images


def resize(images, max_pixels):
    results = []
    for image in images:
        if image.width * image.height <= max_pixels:
            results.append(image)
            continue
        scale = sqrt(max_pixels / (image.width * image.height))
        size = (max(28, int(image.width * scale)), max(28, int(image.height * scale)))
        results.append(image.resize(size, Image.Resampling.BICUBIC))
    return results


def prepare(processor, prompt, images, name, events, max_pixels=None):
    stamp = time.monotonic_ns()
    if images:
        inputs = processor(text=[prompt], images=resize(images, max_pixels) if max_pixels else images, return_tensors="pt")
    else:
        prompt = prompt.replace(IMAGE_PLACEHOLDER, "")
        inputs = processor(prompt, add_special_tokens=False, return_tensors="pt")
    events.append({"name": name, "device": "cpu", "start_ns": stamp, "end_ns": time.monotonic_ns()})
    return inputs


def target_visual(vision, inputs, device):
    pixels = inputs["pixel_values"].to(device=device, dtype=vision.dtype)
    grid = inputs["image_grid_thw"].to(device)
    return vision(pixels, grid_thw=grid).pooler_output


def target_language(model, features, inputs, cache):
    device = model.device
    ids = inputs["input_ids"].to(device)
    grid = inputs["image_grid_thw"].to(device)
    types = inputs["mm_token_type_ids"].to(device)
    embeddings = model.get_input_embeddings()(ids)
    mask, _ = model.model.get_placeholder_mask(ids, embeddings, image_features=features)
    embeddings = embeddings.masked_scatter(mask, features)
    output = model(input_ids=ids, inputs_embeds=embeddings, image_grid_thw=grid, mm_token_type_ids=types,
                   past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    return int(output.argmax())


def draft_visual_prefill(model, inputs, cache, events):
    features = measured(2, "draft_vision", lambda: target_visual(model.model.visual, inputs, model.device), events)
    seed = measured(2, "draft_lm_prefill", lambda: target_language(model, features, inputs, cache), events)
    return seed, features.shape[0]


def compatible_vocab(target_tokenizer, draft_tokenizer):
    target = target_tokenizer.get_vocab()
    draft = draft_tokenizer.get_vocab()
    shared = {i for token, i in draft.items() if target.get(token) == i}
    return shared


@torch.inference_mode()
def evaluate(p, d, encoder, vision_draft, text_draft, target_proc, draft_proc, text_proc, row, images,
             executor, name, output, eoses, block, pixels, shared):
    events = []
    label = name
    drop = name.endswith("_drop")
    name = name.removesuffix("_drop")
    use_draft = name != "native"
    once = name.endswith("_once")
    early = name.endswith("_early") or once
    visual = use_draft and "text" not in name
    use_vision_weights = visual or name.startswith("same_text")
    proposal = vision_draft if use_vision_weights else text_draft
    draft_processor = draft_proc if visual else draft_proc.tokenizer if use_vision_weights else text_proc
    reduced = name.startswith("reduced")
    prompt = row["prompt"]

    def prepare_draft():
        inputs = prepare(draft_processor, prompt, images if visual else [],
                         "draft_processor", events, pixels if reduced else None)
        count = inputs["input_ids"].shape[-1]
        cache = cache_for(proposal, count + output)
        if visual:
            seed, visual_count = draft_visual_prefill(proposal, inputs, cache, events)
        else:
            ids = inputs["input_ids"].to(proposal.device)
            if use_vision_weights:
                proposal.model.rope_deltas = None
            seed = measured(2, "draft_lm_prefill", lambda: int(prefill(proposal, cache, ids).argmax()), events)
            visual_count = 0
        guesses = (measured(2, "early_propose", lambda: propose(proposal, cache, seed, min(block, output - 2)), events)
                   if once else None)
        return cache, count, visual_count, seed, guesses

    start = time.monotonic_ns()
    draft_future = executor.submit(prepare_draft) if early else None
    inputs = prepare(target_proc, prompt, images, "target_processor", events)
    prompt_count = inputs["input_ids"].shape[-1]
    e_features = measured(0, "target_vision", lambda: target_visual(encoder, inputs, "cuda:0"), events)
    imported = measured(1, "embedding_handoff", lambda: e_features.to(p.device, non_blocking=True), events)
    pc, dc = cache_for(p, prompt_count + output), cache_for(d, prompt_count + output)
    first_token = measured(1, "target_lm_prefill", lambda: target_language(p, imported, inputs, pc), events)
    if draft_future:
        draft_cache, draft_count, draft_visual_rows, draft_seed, guesses = draft_future.result()
    else:
        draft_cache, draft_count, draft_visual_rows = None, 0, 0
        draft_seed, guesses = None, None

    def import_target():
        payload = copy_cache(pc, dc, d.device)
        d.model.rope_deltas = p.model.rope_deltas.to(d.device, non_blocking=True)
        return payload + p.model.rope_deltas.nbytes

    kv_bytes = measured(2, "target_kv_handoff", import_target, events)
    first = time.monotonic_ns()
    if use_draft and not early:
        draft_cache, draft_count, draft_visual_rows, draft_seed, guesses = prepare_draft()
    early_match = draft_seed == first_token if once else None
    valid_draft = use_draft and not drop and (not once or early_match)
    tokens, commits = decode(
        d, dc, first_token, output, events, eoses=eoses, draft=proposal if valid_draft else None,
        draft_cache=draft_cache, block=block if valid_draft else 0, early=guesses if valid_draft and early_match else None,
        draft_position_offset=draft_count - prompt_count if valid_draft else 0,
        compatible_ids=shared["vision" if use_vision_weights else "text"] if valid_draft else None, first_block_only=once,
    )
    end = time.monotonic_ns()
    return {"arm": label, "input": prompt_count, "visual_rows": e_features.shape[0], "draft_input": draft_count,
            "draft_visual_rows": draft_visual_rows, "images": len(images), "tokens": tokens,
            "target_visual_embedding_bytes": e_features.nbytes, "target_kv_transfer_bytes": kv_bytes,
            "draft_kv_reserved_bytes": reserved_bytes(draft_cache) if use_draft else 0,
            "early_seed_match": early_match,
            "start_ns": start, "first_ns": first, "end_ns": end, "ttft_ms": (first - start) / 1e6,
            "e2e_ms": (end - start) / 1e6, "decode_ms": (end - first) / 1e6, "commits": commits,
            "events": sorted(events, key=lambda event: event["start_ns"])}


@torch.inference_mode()
def check_target_placement(p, encoder, target_proc, row, images):
    inputs = prepare(target_proc, row["prompt"], images, "warm_processor", [])
    n = inputs["input_ids"].shape[-1]
    local_cache, remote_cache = cache_for(p, n), cache_for(p, n)
    full = {key: tensor.to(p.device) for key, tensor in inputs.items() if key != "attention_mask"}
    native = p(**full, past_key_values=local_cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    features = target_visual(encoder, inputs, "cuda:0").to(p.device)
    embedded = target_language(p, features, inputs, remote_cache)
    exact_cache = sum(torch.equal(left, right) for l, r in zip(local_cache.layers, remote_cache.layers, strict=True)
                      for left, right in zip(l.prefix(), r.prefix(), strict=True))
    return {"target_first_token_exact": int(native.argmax()) == embedded,
            "equal_target_kv_tensors": exact_cache, "total_target_kv_tensors": len(local_cache.layers) * 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--vision-draft", required=True, type=Path)
    parser.add_argument("--text-draft", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--output", type=int, default=16)
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--pixels", type=int, default=156800)
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--once-repeats", type=int, default=0)
    args = parser.parse_args()
    if (args.target.name != TARGET_REVISION or torch.cuda.device_count() != 3 or
            not all(torch.cuda.can_device_access_peer(dst, src) for src, dst in [(0, 1), (1, 2)])):
        parser.error("Use the pinned full Target and three peer-accessible GPUs")
    if args.output < 16 or not 0 < args.block < args.output or args.pixels < 3136:
        parser.error("Invalid fixed generation or reduced-resolution parameters")
    if args.once_repeats < 0:
        parser.error("Specify a nonnegative number of repetitions")
    torch.set_num_threads(2)
    p = load_model(args.target, "cuda:1", AutoModelForImageTextToText)
    d = load_model(args.target, "cuda:2", AutoModelForImageTextToText)
    encoder = deepcopy(p.model.visual).to("cuda:0").eval()
    vd = load_model(args.vision_draft, "cuda:2", AutoModelForImageTextToText)
    td = load_model(args.text_draft, "cuda:2")
    tp, vp = (AutoProcessor.from_pretrained(path) for path in (args.target, args.vision_draft))
    tt = AutoTokenizer.from_pretrained(args.text_draft)
    shared = {arm: compatible_vocab(tp.tokenizer, tokenizer) for arm, tokenizer in [("vision", vp.tokenizer), ("text", tt)]}
    eos = p.generation_config.eos_token_id
    eoses = set(eos if isinstance(eos, (list, tuple)) else (eos,)) if args.natural else set()
    modes = ("full_late", "full_early", "reduced_late", "reduced_early", "text_late", "text_early",
             "full_once", "reduced_once", "text_once", "same_text_late", "same_text_early", "same_text_once")
    if args.once_repeats:
        modes = ("native", "reduced_once", "reduced_once_drop", "same_text_once", "same_text_once_drop")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", buffering=1) as stream, ThreadPoolExecutor(max_workers=1) as executor:
        def put(row):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

        put({"kind": "environment", "model": str(args.target), "vision_draft": str(args.vision_draft),
             "text_draft": str(args.text_draft), "draft_shared_assigned_ids": {k: len(v) for k, v in shared.items()},
             "target_weights_bytes": parameter_bytes(p), "detached_vision_bytes": parameter_bytes(encoder),
             "vision_draft_weights_bytes": parameter_bytes(vd), "text_draft_weights_bytes": parameter_bytes(td),
             "attention": "sdpa", "torch": torch.__version__, "natural": args.natural, "block": args.block,
             "draft_max_pixels": args.pixels, "once_repeats": args.once_repeats})
        for path in args.manifest:
            data = path.read_bytes()
            rows = json.loads(data)["requests"]
            for index, row in enumerate(rows[:args.rows]):
                images = read_images(row)
                key = {"manifest": path.name, "manifest_sha256": sha256(data).hexdigest(), "source": row["source"],
                       "request_id": row["request_id"], "manifest_visual_rows": row["visual_tokens"],
                       "manifest_input_rows": row["total_input_tokens"]}
                run = lambda arm: evaluate(p, d, encoder, vd, td, tp, vp, tt, row, images, executor, arm,
                                           args.output, eoses, args.block, args.pixels, shared)
                if args.once_repeats:
                    for arm in ("native", "reduced_once", "same_text_once"):
                        run(arm)
                    for repeat in range(args.once_repeats):
                        order = list(modes)
                        Random(20261130 + index * 100 + repeat).shuffle(order)
                        values = {arm: run(arm) for arm in order}
                        for arm, result in values.items():
                            comparable = {} if arm == "native" else {"exact": result["tokens"] == values["native"]["tokens"]}
                            put({"kind": "request", **key, "repeat": repeat, **result, **comparable})
                    continue
                if index == 0:
                    put({"kind": "target_placement", **key, **check_target_placement(p, encoder, tp, row, images)})
                    for arm in ("native", *modes):
                        evaluate(p, d, encoder, vd, td, tp, vp, tt, row, images, executor, arm, args.output,
                                 eoses, args.block, args.pixels, shared)
                reference = run("native")
                put({"kind": "request", **key, **reference})
                if index == 0:
                    control = run("native")
                    put({"kind": "request", **key, **control, "arm": "native_aa",
                         "exact": control["tokens"] == reference["tokens"]})
                for arm in modes if index % 2 == 0 else modes[::-1]:
                    result = run(arm)
                    put({"kind": "request", **key, **result, "exact": result["tokens"] == reference["tokens"]})
            print(path, min(args.rows, len(rows)), flush=True)


if __name__ == "__main__":
    main()
