"""Check the native scoring head and first-error contract on held-out ProcessBench."""

import argparse
import asyncio
from collections import Counter
import gzip
import json
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from ..pd_verification_disaggregation.verify import encode, score
from ..pdv_feedback_aware_placement.verifiers import llemma_input
from ..pd_tts_salience_workload_reduction.serve import sha


def first_error(probabilities, threshold):
    return next((i for i, score in enumerate(probabilities) if score < threshold), -1)


async def predict(rows, lane, tokenizer, kind, threshold, batch, context):
    api = encode if kind == "prm" else llemma_input
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
        results = []
        rejected = []
        for left in range(0, len(rows), batch):
            wave = rows[left:left+batch]
            inputs = [api(tokenizer, r["question"], r["steps"]) for r in wave]
            rejected.extend(r["id"] for r, tokens in zip(wave, inputs, strict=True) if len(tokens) > context)
            admitted = [(r,tokens) for r,tokens in zip(wave,inputs,strict=True) if len(tokens) <= context]
            if not admitted:
                continue
            wave,inputs=map(list,zip(*admitted))
            sizes = [len(r["steps"]) for r in wave]
            trace = {}
            outputs = await score(http, lane, inputs, sizes, trace)
            for row, rewards, tokens in zip(wave, outputs, map(len, inputs), strict=True):
                ps = [x[1] for x in rewards]
                pred = first_error(ps, threshold)
                truth = int(row["answer"])
                results.append(dict(id=row["id"], probabilities=ps, pred=pred, label=truth,
                                    steps=len(ps), input_tokens=tokens, exact=pred == truth))
        return results,rejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ready", "prm", "manifest", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--verifier", choices=("prm", "llama"), required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--context", type=int, default=4096)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    if manifest["split"] != "held":
        p.error("Use the held-out split for this diagnostic.")
    rows = manifest["rows"][:a.count]
    ready = json.loads(a.ready.read_text())
    lane = next(x for x in ready["lanes"] if x["role"] == "v")
    tok = AutoTokenizer.from_pretrained(a.prm, local_files_only=True)
    checks,rejected = asyncio.run(predict(rows, lane, tok, a.verifier, a.threshold, a.batch, a.context))
    cm = Counter((r["label"] != -1, r["pred"] != -1) for r in checks)
    tp, fp, fn = cm[True, True], cm[False, True], cm[True, False]
    summary = dict(offered=len(rows), n=len(checks), context_rejected=rejected,
                   reported_errors=sum(r["pred"] != -1 for r in checks),
                   first_error_exact=sum(r["exact"] for r in checks),
                   binary_detect_f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                   tp=tp, fp=fp, fn=fn, tn=cm[False, False])
    with gzip.open(a.out, "xt") as f:
        json.dump(dict(evidence="DIAGNOSTIC", score_threshold=a.threshold,
                       manifest_sha256=sha(a.manifest), ready_sha256=sha(a.ready),
                       verifier_revision=a.prm.name, summary=summary, rows=checks), f)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
