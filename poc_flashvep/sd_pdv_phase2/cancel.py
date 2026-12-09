"""Check cancellation during live speculation. This is not a timing arm."""

import asyncio
from contextlib import asynccontextmanager
import json
from time import monotonic

import aiohttp

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import MODEL_ALIAS


class CutStream:
    def __init__(self, session, limit):
        self.session=session
        self.limit=limit
        self.seen=0
        self.closed=False

    @asynccontextmanager
    async def post(self,url,**kwargs):
        async with self.session.post(url,**kwargs) as response:
            if not kwargs["json"].get("stream"):
                yield response
                return
            tap=self

            class Partial:
                def __getattr__(self,key):
                    return getattr(response,key)

                @property
                def content(self):
                    return self.lines()

                async def lines(self):
                    async for line in response.content:
                        payload=line[5:].strip() if line.startswith(b"data:") else b""
                        if payload and payload!=b"[DONE]":
                            value=json.loads(payload)
                            tap.seen+=sum(len(choice.get("token_ids") or ()) for choice in value.get("choices",()))
                        yield line
                        if tap.seen>=tap.limit:
                            response.close()
                            tap.closed=True
                            break

            yield Partial()


async def cohort(a,plan,src,seed,qps,n,warm,profile=False,offset=0):
    pools={key:[s["url"] for s in plan if s["role"]==key] for key in ("agg","p","d")}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        async def issue(row,i,at,tag,stream=None):
            return await native.bench.timed_request(
                stream or session, MODEL_ALIAS, row,i,at,pools["agg"],pools["p"],pools["d"],tag)
        warmed=await asyncio.gather(*(issue(row,i,monotonic()+.05*(i//2),"warm")
                                     for i,row in enumerate(src["rows"][:warm])))
        if not all(row["status"]=="OK" for row in warmed):
            return dict(status="BLOCKED_WARMUP",summary=None,rows=[],warmups=warmed)
        offered=src["rows"][warm+offset:warm+offset+n]
        zero=monotonic()+.2
        cancel=CutStream(session,6)
        rows=await asyncio.gather(*(issue(row,i,zero+i/qps,"cancellation",
                                          cancel if i==0 else None)
                                    for i,row in enumerate(offered)))
        before_reuse=await native.metrics(session,plan)
        repeat=await issue(offered[0],0,monotonic()+.2,"after-cancellation")
        return dict(status="CORRECTNESS_ONLY",workload=src["workload"],qps=qps,zero=zero,
                    rows=rows,warmups=warmed,summary=native.summarize(rows,zero),
                    expected_cancellation=dict(closed=cancel.closed,emitted_before_close=cancel.seen,
                                               retained_prefix=rows[0]["output_ids"],refill=repeat,
                                               siblings_complete=all(r["status"]=="OK" for r in rows[1:]),
                                               engine_gauges_before_reuse=before_reuse))
