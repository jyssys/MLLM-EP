"""Measure Native serving after covering the top-p sampler's small-batch buckets."""

import asyncio
import json
from time import monotonic
from urllib.parse import urlsplit

import aiohttp

from .. import prefix_client


# On the observed H100, the split-row top-p launcher uses 32, 16, 8, 4,
# and 2 splits at these batch sizes. HTTP n is only the submitted shape.
BUCKETS=(2,6,12,24,36)
PROMPT="For startup validation only, list several consecutive integers:"


def max_seqs(lane):
    cmd=lane["cmd"]
    return int(cmd[cmd.index("--max-num-seqs")+1])


def url(lane):
    raw=urlsplit(lane["url"])
    if raw.scheme!="http" or raw.hostname!="127.0.0.1" or not raw.port or raw.path not in ("","/"):
        raise ValueError("The sampler primer needs a verified local Native worker.")
    return f"http://127.0.0.1:{raw.port}/v1/completions"


async def prime(ready,temperature):
    began=monotonic()
    lanes=[lane for lane in ready["lanes"] if lane["role"] in ("agg","d")]
    if not lanes or any(max_seqs(lane)<1 for lane in lanes):
        raise ValueError("Require at least one local generation or decode lane.")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=100)) as http:
        async def one(lane):
            shapes=sorted(set(min(max_seqs(lane),n) for n in BUCKETS))
            result=[]
            for n in shapes:
                start=monotonic()
                body=dict(model="poc", prompt=PROMPT, n=n, seed=743180,
                          max_tokens=4, ignore_eos=True, top_p=.95, top_k=20,
                          temperature=temperature, cache_salt="pdvu-sampler-warm-only")
                async with http.post(url(lane),json=body) as response:
                    if response.status!=200:
                        raise ValueError(f'Native {lane["role"]} sampler warm-up returned HTTP {response.status}.')
                    doc=await response.json()
                if len(doc["choices"])!=n or any(v["finish_reason"]!="length" for v in doc["choices"]):
                    raise ValueError("The warm-up did not complete all sampler probe sequences.")
                result.append(dict(n=n,outcome="COMPLETED",wall_s=monotonic()-start))
            return dict(worker=lane["index"],role=lane["role"],gpu=lane["gpu"],requests=result)
        results=await asyncio.gather(*(one(lane) for lane in lanes))
    return dict(scope="STARTUP_WARM_CONFIGURATION_NOT_MEASURED_GPU_WORK",
                wall_s=monotonic()-began,workers=results,
                caveat="Submitted n is not a measured Native sampler batch.")


def main():
    prior=prefix_client.serve

    async def serve(a,ready,rows,verifier,warm_rows):
        info=await prime(ready,a.temperature)
        print(json.dumps({"primer":info}),flush=True)
        raw=await prior(a,ready,rows,verifier,warm_rows)
        raw["sampler_priming"]=info
        return raw

    prefix_client.serve=serve
    prefix_client.main()


if __name__=="__main__":
    main()
