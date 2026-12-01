"""Run matched prefill and native verification over original model weights and KV."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random


WORKER = "poc_flashvep.chunked_prefill_sd_coexecution.mixed_worker.MixedWorker"


def experiment(prefill, requests, width):
    arms = [("M0", prefill, 0, 0), ("M1", 0, requests, 1), ("M3", prefill, requests, 1)]
    if prefill > requests:
        arms.append(("F3", prefill - requests, requests, 1))
    if width > 1:
        arms += [("M2", 0, requests, width), ("M4", prefill, requests, width)]
        if prefill > requests * width:
            arms.append(("F4", prefill - requests * width, requests, width))
    return arms


def measure(llm, arms, randomizer, repeats, operators):
    def run(count, profile=False):
        orders = [randomizer.sample(arms, len(arms)) for _ in range(count)]
        values, = llm.collective_rpc("mixed_measure", args=(orders, profile))
        return values

    run(2)
    before = run(repeats)
    if not operators:
        return {"clean": before}
    profile = run(repeats, True)
    return {"clean": before, "operators": profile, "clean_after": run(repeats)}


def capture(llm, prompts, method):
    from vllm import SamplingParams
    from .mixed_worker import prompt_key

    llm.collective_rpc("mixed_clear")
    if method != "ar":
        llm.collective_rpc("mixed_capture_proposals")
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": tokens} for tokens in prompts],
            SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False,
        )
    finally:
        proposal, = llm.collective_rpc("mixed_finish_capture") if method != "ar" else ({},)
    if len(outputs) != len(prompts):
        raise ValueError("The native capture returned fewer requests than submitted")
    result = []
    for item, tokens in zip(outputs, prompts, strict=True):
        if item.prompt_token_ids != tokens or len(item.outputs[0].token_ids) != 16:
            raise ValueError("Native proposal capture changed the frozen request contract")
        key = prompt_key(tokens)
        draft = proposal[key] if method != "ar" else []
        if any(t < 0 for t in draft):
            raise ValueError("The first native proposal contains placeholder slots")
        result.append({
            "prompt": tokens, "prompt_sha": key, "seed": item.outputs[0].token_ids[0], "draft": draft,
            "output": list(item.outputs[0].token_ids),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("ar", "eagle3", "dflash"), required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-tokens", type=int, default=3)
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 16384, 32768])
    parser.add_argument("--prefill", nargs="+", type=int, default=[128, 256, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--prefill-offset", type=int, default=8192)
    parser.add_argument("--cache-gib", type=float, default=48)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--eager-operators", action="store_true")
    parser.add_argument("--gpm", action="store_true")
    parser.add_argument("--divergence", type=Path, help="Observed common prefixes for teacher-forced replay")
    args = parser.parse_args()
    if (args.method == "ar") == bool(args.draft) or min(args.contexts + args.prefill + args.batches) < 1:
        parser.error("Use supported positive shapes and the target-compatible draft checkpoint")
    if args.prefill_offset < 1 or args.repeats < 2:
        parser.error("The warmed prefix and repeated measurements are required")

    import torch
    import vllm

    torch.set_num_threads(2)
    source_bytes = args.source.read_bytes()
    distinct = {}
    for row in json.loads(source_bytes)["requests"]:
        distinct.setdefault(row["input_sha256"], row)
    sources = list(distinct.values())
    width = 1
    config = None
    if args.draft:
        width = (json.loads((args.draft / "config.json").read_text())["block_size"]
                 if args.method == "dflash" else args.draft_tokens + 1)
        config = {"method": args.method, "num_speculative_tokens": width - 1,
                  "model": str(args.draft.resolve(strict=True))}
    nr = max(args.batches)
    prefill_length = args.prefill_offset + max(args.prefill) + 16
    divergences = json.loads(args.divergence.read_text()) if args.divergence else []
    length = max(max(args.contexts) + 64, prefill_length,
                 max((len(d["prompt"]) + 64 for d in divergences), default=0))
    max_rows = max(8192, max(args.prefill) + width * nr)
    reserve = max(0, width - 2) * (nr + 1) if args.method == "dflash" else 0
    llm = vllm.LLM(
        model=str(args.model.resolve(strict=True)), dtype="bfloat16", enforce_eager=args.eager_operators,
        max_num_seqs=nr + 1, max_num_batched_tokens=max_rows + reserve, max_model_len=length,
        kv_cache_memory_bytes=int(args.cache_gib * 2**30), block_size=16,
        async_scheduling=False, enable_chunked_prefill=True, enable_prefix_caching=False,
        attention_backend="FLASH_ATTN", speculative_config=config,
        worker_extension_cls=WORKER,
    )
    layout, = llm.collective_rpc("composability_layout")
    grain = layout["cache_groups"][0]["block_tokens"]
    randomizer = Random(6821)
    prefill = sources[0]["prompt_token_ids"][:prefill_length]
    if len(prefill) != prefill_length or len(layout["cache_groups"]) != 1:
        raise ValueError("The replay needs one full-attention page group and a sufficiently long source")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", buffering=1) as f:
        def write(kind, **values):
            f.write(json.dumps({"kind": kind} | values, separators=(",", ":")) + "\n")

        contract = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        write("environment", kwargs=contract, vllm=vllm.__version__, torch=torch.__version__,
              source_sha256=sha256(source_bytes).hexdigest(), layout=layout, width=width,
              model_config_sha256=sha256((args.model / "config.json").read_bytes()).hexdigest(),
              draft_config_sha256=sha256((args.draft / "config.json").read_bytes()).hexdigest() if args.draft else None,
              prefill_id=sources[0]["source_id"])
        if args.divergence:
            for d in divergences:
                if len(d["draft"]) < width - 1:
                    raise ValueError("Divergence replay lacks the registered continuation width")
                residency, = llm.collective_rpc("mixed_prepare", args=(prefill, args.prefill_offset, [d]))
                logits, = llm.collective_rpc("mixed_margin", args=(width, min(args.prefill)))
                write("divergence", target_layout=layout["graph_mode"], residency=residency,
                      context=len(d["prompt"]), logits=logits, **{k: v for k, v in d.items() if k != "prompt"})
            return
        for context in args.contexts:
            available = layout["cache_num_blocks"] - 1 - ceil((prefill_length + 1) / grain)
            fits = min(nr, available // ceil((context + width) / grain), len(sources) - 1)
            batches = [batch for batch in args.batches if batch <= fits]
            if not batches:
                write("not_run", context=context, reason="Original prefix KV exceeds the physical page budget")
                continue
            input_path = args.source.with_name(f"{context}x128-n128.json")
            inputs = input_path.read_bytes() if input_path.is_file() else source_bytes
            controls = json.loads(inputs)["requests"]
            prompts = [row["prompt_token_ids"][:context] for row in controls[1:1 + max(batches)]]
            if any(len(row) != context for row in prompts):
                raise ValueError("The input trace is shorter than a requested context")
            baseline = capture(llm, prompts, args.method)
            if any(len(row["draft"]) != width - 1 for row in baseline):
                raise RuntimeError("Native proposals did not match the expected verification width")
            residency, = llm.collective_rpc("mixed_prepare", args=(prefill, args.prefill_offset, baseline))
            write("setup", context=context, decode_input_sha256=sha256(inputs).hexdigest(),
                  baseline=[{k: v for k, v in row.items() if k != "prompt"} for row in baseline],
                  skipped_batches=sorted(set(args.batches) - set(batches)), residency=residency)
            configurations = [(p, b, width) for p in args.prefill for b in batches]
            if width > 2 and not args.eager_operators:
                configurations += [(p, b, q) for p in args.prefill if p in (256, 1024, 4096)
                                   for b in batches if b in (1, 8) for q in (2, 4, 8) if q < width]
            randomizer.shuffle(configurations)
            for p, b, q in configurations:
                values = measure(llm, experiment(p, b, q), randomizer, args.repeats, args.eager_operators)
                write("comparison", prefill=p, context=context, batch=b, width=q, **values)
            if args.gpm and 1024 in args.prefill and 4 in batches:
                for arm in experiment(1024, 4, width):
                    if arm[0] not in ("M0", "M1", "M2", "M4"):
                        continue
                    profiles, = llm.collective_rpc("mixed_gpm", args=(arm, 128))
                    write("gpm", prefill=1024, context=context, batch=4, width=width, name=arm[0], **profiles)


if __name__ == "__main__":
    main()
