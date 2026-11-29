"""First-block drafting beside the native Target-only NIXL Decode engine."""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from aiohttp import ClientSession, ClientTimeout, UnixConnector, web
import numpy as np


def prompt_key(tokens):
    return sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()


def publish(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


class FirstBlockProposer:
    """A vLLM custom proposer. The original Target still verifies each token."""

    def __init__(self, config):
        self.store = Path(os.environ["HYBRID_DRAFT_STORE"])
        self.lengths = set(map(int, os.environ["HYBRID_DRAFT_LENGTHS"].split(",")))
        self.limit = config.speculative_config.num_speculative_tokens

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        proposals = []
        for i, sampled in enumerate(sampled_token_ids):
            length = int(num_tokens_no_spec[i]) - 1
            replacement = []
            if len(sampled) == 1 and length in self.lengths:
                key = prompt_key(token_ids_cpu[i, :length])
                path = self.store / (key + ".json")
                if path.exists():
                    data = json.loads(path.read_text())
                    path.unlink()
                    if sampled[0] == data["seed"]:
                        replacement = data["tokens"][:self.limit]
                    with (self.store / "verified-inputs.jsonl").open("a") as stream:
                        stream.write(json.dumps({"key": key, "id": data["id"], "target_seed": sampled[0],
                                                 "draft_seed": data["seed"], "submitted": len(replacement),
                                                 "host_ns": time.monotonic_ns()}) + "\n")
            proposals.append(replacement)
        return proposals


class EarlyAdmission:
    def __init__(self, session, store, receipts, block):
        self.session = session
        self.store = store
        self.receipts = receipts
        self.block = block
        self.claims = 0
        self.active = None
        self.counter = 0
        self.mode = None
        self.sound = True
        self.repeated_prompts = set()
        self.reasons = Counter()

    async def prepare(self, nonce, tokens, key):
        receipt = {"id": nonce, "kind": "prepare", "key": key, "sent_ns": time.monotonic_ns()}
        try:
            async with self.session.post("http://draft/prepare", json={
                "id": nonce, "prompt": tokens, "key": key, "draft_tokens": self.block,
            }) as response:
                response.raise_for_status()
                receipt.update(await response.json())
        except Exception as error:
            self.sound = False
            receipt["error"] = repr(error)
            raise RuntimeError("Could not confirm that the D draft has retired") from error
        finally:
            receipt["returned_ns"] = time.monotonic_ns()
            (self.store / f"{nonce}.cancel").unlink(missing_ok=True)
            with self.receipts.open("a") as output:
                output.write(json.dumps(receipt) + "\n")
        return receipt

    def maybe_start(self, tokens, output, previous_p, previous_d):
        if self.mode is None:
            return None
        if not self.sound:
            self.reasons["unconfirmed_retirement"] += 1
            return None
        if self.claims or previous_d:
            self.reasons["native_d_reserved"] += 1
            return None
        if previous_p:
            self.reasons["older_p_inflight"] += 1
            return None
        if self.active and not self.active[1].done():
            self.reasons["previous_draft_active"] += 1
            return None
        if self.mode == "adaptive" and output <= 32:
            self.reasons["short_budget_fifo"] += 1
            return None
        if not 4096 <= len(tokens) <= 24576:
            self.reasons["input_length"] += 1
            return None
        key = prompt_key(tokens)
        path = self.store / (key + ".json")
        if key in self.repeated_prompts or path.exists():
            self.reasons["prompt_identity"] += 1
            return None
        self.reasons["submitted"] += 1
        self.counter += 1
        nonce = f"draft-{self.counter}"
        self.active = nonce, asyncio.create_task(self.prepare(nonce, tokens, key))
        return nonce

    async def before_decode(self):
        self.claims += 1
        start = time.monotonic()
        try:
            if self.active:
                nonce, task = self.active
                if not task.done():
                    (self.store / f"{nonce}.cancel").touch()
                await asyncio.shield(task)
            if not self.sound:
                raise RuntimeError("D draft retirement was unconfirmed")
            return (time.monotonic() - start) * 1000
        except BaseException:
            self.claims -= 1
            raise

    def release(self, clean):
        self.claims -= 1
        if not clean:
            self.sound = False

    async def drain(self):
        if self.active:
            _, task = self.active
            await asyncio.shield(task)
        if self.claims:
            raise RuntimeError("D requests remain outstanding at cohort retirement")
        for path in self.store.glob("*.json"):
            path.unlink()
        self.active = None


def worker_session(socket):
    return ClientSession(connector=UnixConnector(path=socket), timeout=ClientTimeout(total=15), trust_env=False)


async def wait_ready(session, worker):
    deadline = time.monotonic() + 200
    while time.monotonic() < deadline and worker.poll() is None:
        try:
            async with session.get("http://draft/health", timeout=2) as response:
                if response.ok:
                    return await response.json()
        except (OSError, TimeoutError):
            pass
        await asyncio.sleep(.5)
    raise RuntimeError("D draft sidecar did not initialize")


def run_sidecar(args):
    import torch

    from .physical_spec import cache_for, forward, load_model, parameter_bytes, prefill, register_fa3

    torch.set_num_threads(2)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H200":
        raise ValueError("The sidecar requires one explicitly selected Decode GPU")
    register_fa3()
    model = load_model(args.draft, "cuda:0", attention="hybrid_fa3")
    primary = model.model
    prepare_lock = asyncio.Lock()

    @torch.inference_mode()
    def prepare(body):
        key, nonce = body["key"], body["id"]
        cancel = args.store / f"{nonce}.cancel"
        tokens = body["prompt"]
        if prompt_key(tokens) != key or not 1 <= len(tokens) <= 24576 or not 1 <= body["draft_tokens"] <= 16:
            raise ValueError("Invalid prepared prompt or block")
        started = time.monotonic_ns()
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
        ids = torch.tensor([tokens], device=model.device)
        cache = cache_for(model, len(tokens) + body["draft_tokens"])
        stats = {"started_ns": started, "prefilled": 0, "generated": 0, "published": False,
                 "quantum_ms": [], "cancelled": False}
        seed = None
        for start in range(0, len(tokens), args.chunk):
            if cancel.exists():
                stats["cancelled"] = True
                break
            value = ids[:, start:start + args.chunk]
            begin = time.monotonic_ns()
            if start + value.shape[-1] == len(tokens):
                seed = int(prefill(model, cache, value).argmax())
            else:
                primary(input_ids=value, past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            stats["quantum_ms"].append((time.monotonic_ns() - begin) / 1e6)
            stats["prefilled"] += value.shape[-1]
        proposals = []
        if seed is not None:
            value = torch.tensor([[seed]], device=model.device)
            for _ in range(body["draft_tokens"]):
                if cancel.exists():
                    stats["cancelled"] = True
                    break
                begin = time.monotonic_ns()
                value = forward(model, cache, value).argmax(dim=-1)
                proposals.append(int(value))
                stats["quantum_ms"].append((time.monotonic_ns() - begin) / 1e6)
        if proposals:
            publish(args.store / (key + ".json"), {"seed": seed, "id": nonce, "tokens": proposals})
            stats["published"] = True
        stats["generated"] = len(proposals)
        stats["draft_peak_extra_allocated_bytes"] = torch.cuda.max_memory_allocated() - resident
        stats["draft_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        stats["finished_ns"] = time.monotonic_ns()
        return stats

    async def receive(request):
        data = await request.json()
        async with prepare_lock:
            record = await asyncio.to_thread(prepare, data)
        return web.json_response(record)

    async def health(_):
        return web.json_response({"attention": model.config._attn_implementation, "weight_bytes": parameter_bytes(model)})

    my_app = web.Application()
    my_app.router.add_get("/health", health)
    my_app.router.add_post("/prepare", receive)
    web.run_app(my_app, path=args.socket, print=None, access_log=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()
    run_sidecar(args)


if __name__ == "__main__":
    main()
