"""Measure native vLLM HTTP arms on a shared, fixed open-loop arrival trace."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import re
from time import monotonic, time
from uuid import uuid4

import aiohttp


def percentile(values, level):
    if not values:
        return None
    values = sorted(values)
    rank = level * (len(values) - 1)
    lower, upper = math.floor(rank), math.ceil(rank)
    return values[lower] + (rank - lower) * (values[upper] - values[lower])


def quantiles(values, levels=(.5, .95, .99)):
    return {f"p{round(level * 100)}": percentile(values, level) for level in levels}


def prompt_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def count_leaves(value):
    if isinstance(value, dict):
        return sum(count_leaves(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(count_leaves(item) for item in value)
    return int(isinstance(value, int) and not isinstance(value, bool))


def completion_body(model, row):
    natural = row.get("natural", False)
    body = {
        "model": model, "prompt": row["prompt"], "max_tokens": row["output_tokens"],
        "temperature": 0, "top_p": 1, "ignore_eos": not natural, "stream": True,
        "stream_options": {"include_usage": True}, "return_token_ids": True,
        "seed": 17,
    }
    if row.get("cache_salt"):
        body["cache_salt"] = row["cache_salt"]
    return body


async def timed_request(session, model, row, ordinal, scheduled, agg, prefill, decode, tag):
    delay = scheduled - monotonic()
    if delay > 0:
        await asyncio.sleep(delay)
    ident = f"{tag}-{ordinal}-{row['id']}"
    result = {
        "id": row["id"], "requested_id": ident, "scheduled": scheduled, "sent": monotonic(),
        "input_tokens": len(row["prompt"]), "prompt_sha256": prompt_hash(row["prompt"]),
        "expected_output_tokens": row["output_tokens"], "natural": row.get("natural", False),
        "output_ids": [], "token_times": [], "delivery_chunks": [], "status": "FAILED",
    }
    payload = completion_body(model, row)
    try:
        if not agg:
            url = prefill[ordinal % len(prefill)]
            result.update(p_target=url, p_send=monotonic())
            p_body = {
                **payload, "max_tokens": 1, "stream": False, "stream_options": None,
                "kv_transfer_params": {
                    "do_remote_decode": True, "do_remote_prefill": False,
                    "remote_engine_id": None, "remote_block_ids": None,
                    "remote_host": None, "remote_port": None,
                },
            }
            async with session.post(f"{url}/v1/completions", json=p_body,
                                    headers={"x-request-id": f"{ident}-P"}) as reply:
                if reply.status != 200:
                    raise RuntimeError(f"prefill HTTP {reply.status}: {(await reply.text())[:350]}")
                result["p_headers"] = monotonic()
                response = await reply.json()
            result["p_ready"] = monotonic()
            result["p_id"] = response.get("id")
            result["p_usage"] = response.get("usage")
            params = response.get("kv_transfer_params")
            if not params or not params.get("do_remote_prefill") or not count_leaves(params.get("remote_block_ids")):
                raise RuntimeError("Native P did not return a usable KV transfer descriptor")
            block_ids = params["remote_block_ids"]
            result["handoff"] = {
                "block_entries": count_leaves(block_ids),
                "groups": [count_leaves(group) for group in block_ids] if isinstance(block_ids, list)
                          and block_ids and isinstance(block_ids[0], (list, tuple, dict)) else None,
                "remote_num_tokens": params.get("remote_num_tokens"),
                "disclosed_keys": sorted(params.keys()),
            }
            payload["kv_transfer_params"] = params
        pool = agg or decode
        url = pool[ordinal % len(pool)]
        result.update(emitter_target=url, emitter_send=monotonic())
        async with session.post(f"{url}/v1/completions", json=payload,
                                headers={"x-request-id": f"{ident}-emit"}) as reply:
            result["emitter_headers"] = monotonic()
            if reply.status != 200:
                raise RuntimeError(f"emitter HTTP {reply.status}: {(await reply.text())[:350]}")
            async for line in reply.content:
                now = monotonic()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    result["sse_done"] = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"stream error: {str(event['error'])[:350]}")
                if event.get("usage") is not None:
                    result["usage"] = event["usage"]
                if event.get("id"):
                    result["emitter_id"] = event["id"]
                for choice in event.get("choices", []):
                    if choice.get("finish_reason"):
                        result["finish_reason"] = choice["finish_reason"]
                    ids = choice.get("token_ids") or []
                    if ids:
                        result["output_ids"].extend(ids)
                        result["token_times"].extend([now] * len(ids))
                        result["delivery_chunks"].append(len(ids))
        if not result.get("sse_done") or not result.get("finish_reason"):
            raise RuntimeError("Incomplete stream")
        length = len(result["output_ids"])
        if result["natural"]:
            if not 1 <= length <= result["expected_output_tokens"]:
                raise RuntimeError(f"Invalid natural output length: {length}")
        elif length != result["expected_output_tokens"]:
            raise RuntimeError(f"Fixed output contract failed: {length}")
        if result.get("usage", {}).get("completion_tokens") != length:
            raise RuntimeError("Stream token IDs and server usage disagree")
        if result.get("usage", {}).get("prompt_tokens") != result["input_tokens"]:
            raise RuntimeError("Server prompt length differs from frozen request")
        result["status"] = "OK"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    result["done"] = monotonic()
    return result


METRIC_KEEP = re.compile(
    r"prefix_cache|kv_transfer|nixl|num_requests_|kv_cache_usage|request_queue_time|"
    r"request_prefill_time|request_decode_time|request_inference_time|"
    r"time_to_first_token|inter_token_latency|iteration_tokens|prompt_tokens|generation_tokens"
)


async def metric_snapshot(session, urls):
    snapshots = []
    for role, url in urls:
        snapshot = {"role": role, "url": url, "time": monotonic()}
        try:
            async with session.get(url + "/metrics", timeout=5) as reply:
                if reply.status != 200:
                    raise RuntimeError(f"metrics HTTP {reply.status}")
                snapshot["lines"] = [
                    line for line in (await reply.text()).splitlines()
                    if not line.startswith("#") and METRIC_KEEP.search(line)
                ]
        except Exception as exc:
            snapshot["error"] = f"{type(exc).__name__}: {exc}"
        snapshots.append(snapshot)
    return snapshots


def request_metrics(row):
    times = row["token_times"]
    gaps = [(b - a) * 1_000 for a, b in zip(times, times[1:])]
    positive = [v for v in gaps if v > 0]
    first = (times[0] - row["scheduled"]) * 1_000 if times else None
    tpot = (times[-1] - times[0]) * 1_000 / len(gaps) if gaps else None
    decode_success = (row["status"] == "OK" and tpot is not None and
                      tpot <= 33 and all(v <= 34 for v in positive))
    return {
        "ttft_ms": first, "ttft_send_ms": (times[0] - row["sent"]) * 1_000 if times else None,
        "tpot_ms": tpot, "positive_delivery_gaps_ms": positive,
        "first_second_ms": gaps[0] if gaps else None, "zero_gap_count": len(gaps) - len(positive),
        "e2e_ms": (row["done"] - row["scheduled"]) * 1_000,
        "dispatch_delay_ms": (row["sent"] - row["scheduled"]) * 1_000,
        "p_http_ms": (row["p_ready"] - row["p_send"]) * 1_000 if "p_ready" in row else None,
        "emitter_to_first_ms": (times[0] - row["emitter_send"]) * 1_000 if times else None,
        "decode_success": decode_success, "joint_success": decode_success and first is not None and first <= 5_000,
    }


def summarize(rows, zero):
    if not rows:
        raise ValueError("Empty cohort")
    pairs = [(row, request_metrics(row)) for row in rows]
    complete = [(row, metrics) for row, metrics in pairs if row["status"] == "OK"]
    span = max(row["done"] for row in rows) - zero
    offered_span = max(row["scheduled"] for row in rows) - zero
    gaps = [gap for _, v in complete for gap in v["positive_delivery_gaps_ms"]]
    requests_decode = sum(v["decode_success"] for _, v in pairs)
    requests_joint = sum(v["joint_success"] for _, v in pairs)
    inputs = sum(row["input_tokens"] for row, _ in complete)
    outputs = sum(len(row["output_ids"]) for row, _ in complete)
    fields = ["ttft_ms", "ttft_send_ms", "tpot_ms", "first_second_ms", "e2e_ms", "p_http_ms", "emitter_to_first_ms"]
    result = {field: quantiles([v[field] for _, v in complete if v[field] is not None]) for field in fields}
    result.update({
        "offered": len(rows), "completed": len(complete), "failed": len(rows) - len(complete),
        "first_arrival_to_drain_s": span, "offered_last_arrival_s": offered_span,
        "realized_offered_req_s": (len(rows) - 1) / offered_span if offered_span > 0 else None,
        "completed_req_s": len(complete) / span, "joint_goodput_req_s": requests_joint / span,
        "joint_output_tok_s": sum(len(row["output_ids"]) for row, v in complete if v["joint_success"]) / span,
        "input_tok_s": inputs / span, "output_tok_s": outputs / span,
        "positive_delivery_gap_ms": {**quantiles(gaps, (.95, .99)), "max": max(gaps, default=None)},
        "zero_gap_count": sum(v["zero_gap_count"] for _, v in complete), "positive_gap_count": len(gaps),
        "decode_success": requests_decode, "joint_success": requests_joint,
        "decode_attainment": requests_decode / len(rows), "joint_attainment": requests_joint / len(rows),
        "tpot_eligible_completed": sum(v["tpot_ms"] is not None for _, v in complete),
        "dispatch_delay_ms": quantiles([v["dispatch_delay_ms"] for _, v in pairs]),
    })
    return result


def validate_manifest(value):
    rows = value["rows"]
    offsets = [row["at_s"] for row in rows]
    if not offsets or offsets[0] != 0 or sorted(offsets) != offsets or not all(map(math.isfinite, offsets)):
        raise ValueError("Arrival trace must start at zero and must be finite and nondecreasing")
    if len(set(row["id"] for row in rows)) != len(rows):
        raise ValueError("Duplicate request identity")
    for row in rows + value.get("warmups", []):
        if not row["prompt"] or row["output_tokens"] < 16:
            raise ValueError("Prompt is empty or output contract is below 16 tokens")
        if row.get("prompt_sha256") and prompt_hash(row["prompt"]) != row["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch: {row['id']}")


async def run(args, manifest):
    servers = [("agg", url) for url in args.agg] + [("p", url) for url in args.prefill] + [
        ("d", url) for url in args.decode
    ]
    tag = uuid4().hex[:12]
    warm = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=args.timeout)) as session:
        for index, row in enumerate(manifest.get("warmups", [])):
            warm.append(await timed_request(session, args.model, row, index, monotonic(),
                                            args.agg, args.prefill, args.decode, tag + "-warm"))
        before = await metric_snapshot(session, servers)
        if all(row["status"] == "OK" for row in warm):
            zero = monotonic() + .1
            rows = await asyncio.gather(*(
                timed_request(session, args.model, row, index, zero + row["at_s"],
                              args.agg, args.prefill, args.decode, tag)
                for index, row in enumerate(manifest["rows"])
            ))
            metrics = summarize(rows, zero)
        else:
            rows, metrics, zero = [], None, None
        after = await metric_snapshot(session, servers)
    return {
        "status": "MEASURED_ONLINE_SCREEN" if metrics is not None else "BLOCKED_WARMUP",
        "architecture": "agg" if args.agg else "physical_pd",
        "first_token_contract": "Discard P sample. Forward D stream." if args.prefill else "Agg stream.",
        "client_transport": "One host-side open-loop engine client/router. No output pacing.",
        "servers": servers, "model": args.model, "run_id": tag, "zero": zero,
        "host_epoch_at_end": time(), "warmups": warm, "rows": rows, "summary": metrics,
        "metrics_before": before, "metrics_after": after,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--agg", default="")
    parser.add_argument("--prefill", default="")
    parser.add_argument("--decode", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    for flag in ("agg", "prefill", "decode"):
        setattr(args, flag, tuple(url.rstrip("/") for url in getattr(args, flag).split(",") if url))
    if not ((args.agg and not args.prefill and not args.decode)
            or (not args.agg and args.prefill and args.decode)):
        parser.error("Provide either --agg or both --prefill and --decode")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    validate_manifest(manifest)
    if args.output.exists():
        parser.error("Output is already present")
    result = asyncio.run(run(args, manifest))
    result.update(manifest_path=str(args.manifest), manifest_sha256=hashlib.sha256(raw).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(str(args.output), result["status"], result["summary"], flush=True)
    if result["summary"] is None or result["summary"]["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
