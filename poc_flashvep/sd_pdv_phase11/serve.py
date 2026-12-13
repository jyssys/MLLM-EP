"""Launch Native P/DV with an explicit K for every DV worker."""

import argparse
import asyncio
from contextlib import ExitStack
from pathlib import Path
import sys
from time import monotonic, time
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import MODEL_ALIAS
from ..sd_pdv_phase2.cancel import CutStream
from ..sd_pdv_phase4 import serve as layout_engine
from ..sd_pdv_phase6 import serve as runtime
from ..sd_pdv_phase7.common import digest, origin, read, write
from ..sd_pdv_phase10.serve import option, source_manifest as pinned_sources
from .routing import POLICIES, Router

SUPPORTED = {"ar":{0},"dflash":{7,15},"eagle3":{3,5,7}}


def sources():
    own = Path(__file__).parent
    return pinned_sources() | {f"sd_pdv_phase11/{n}":digest(own/n)
                              for n in ("serve.py","routing.py")}


class DeferredChoice:
    """Select a worker when the Native client has the P-side KV descriptor."""

    def __init__(self, router, row, ordinal, forced=None):
        self.router, self.row, self.ordinal, self.forced = router, row, ordinal, forced
        self.worker = self.receipt = None

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index!=0:
            raise IndexError(index)
        if self.worker is None:
            self.worker,self.receipt = self.router.choose(self.row,self.ordinal,self.forced)
        return self.worker.url


async def invoke(original, router, tap, model, row, ordinal, at, p_workers, tag,
                 cut=False, forced=None):
    choice = DeferredChoice(router,row,ordinal,forced)
    stream = CutStream(tap,6) if cut else tap
    result = spec = metrics = None
    try:
        result = await original(stream,model,row,ordinal,at,[],p_workers,choice,tag)
        spec = tap.stats if isinstance(tap,native.DetailedReceipt) else None
        if result["status"]=="OK":
            metrics = native.bench.request_metrics(result)
        result.update(document_group=row.get("document_group") or origin(row),
                      source=origin(row),routing=choice.receipt)
        if cut:
            result["explicit_cancellation"] = dict(closed=stream.closed,emitted=stream.seen)
        return result
    finally:
        if choice.worker is not None:
            router.release(choice.worker,choice.receipt,result or {},metrics,spec)


def cohort_hook(cfg, fit):
    original_cohort = layout_engine.split.split_cohort
    original_request = native.bench.timed_request
    original_metrics = native.metrics

    async def cohort(a, plan, src, seed, qps, n, warm, profile=False, offset=0):
        n = next((i for w,r,i in cfg["counts"] if (w,r)==(src["workload"],qps)),n)
        if not cfg["ks"]:
            data=await original_cohort(a,plan,src,seed,qps,n,warm,profile,offset)
            if data.get("rows"):
                for got,request in zip(data["rows"],src["rows"][warm+offset:warm+offset+n],strict=True):
                    got.update(document_group=request.get("document_group") or origin(request),
                               source=origin(request),domain=request.get("domain"))
            return data
        router = Router(plan,cfg["policy"],fit,seed,cfg["tpot"],cfg["burst"])
        if cfg["cancel"]:
            return await cancelled(a, plan, src, seed, qps, n, warm, offset,
                                   router,original_request,cfg["cancel_fresh_http"])

        async def timed(session, model, row, ordinal, at, agg, prefill, decode, tag):
            if agg:
                raise ValueError("The heterogeneous router requires Native P/DV.")
            return await invoke(original_request,router,session,model,row,ordinal,at,prefill,tag)

        async def metrics(session, plan, *args):
            data = await original_metrics(session,plan,*args)
            router.observe(data)
            return data

        with patch.object(native.bench,"timed_request",timed),patch.object(native,"metrics",metrics):
            data = await original_cohort(a,plan,src,seed,qps,n,warm,profile,offset)
        data.update(phase11_routing=cfg, routing_feedback=router.updates,
                    dv_workers=[dict(gpu=w.gpu,k=w.k,url=w.url) for w in router.workers])
        return data
    return cohort


async def cancelled(a, plan, src, seed, qps, n, warm, offset, router, original, fresh_http):
    """Cancel one stream per DV worker and replay each released route."""
    p_urls = [s["url"] for s in plan if s["role"]=="p"]
    warm_rows = src["rows"][:warm]
    test = src["rows"][warm+offset:warm+offset+n]
    count = len(router.workers)
    if len(test)!=n or n<=count or n>24:
        raise ValueError("Use a small cohort with at least one live sibling.")
    connector = aiohttp.TCPConnector(force_close=fresh_http,limit=0)
    async with aiohttp.ClientSession(connector=connector,
                                     timeout=aiohttp.ClientTimeout(total=a.timeout)) as ses:
        async def call(row,i,at,tag,cut=False,worker=None):
            tap = native.DetailedReceipt(ses)
            r = await invoke(original,router,tap,MODEL_ALIAS,row,i,at,p_urls,tag,cut,worker)
            return r|dict(speculative_decoding=tap.stats)
        tag = f"xi-cancel-{time():.6f}"
        at = monotonic()+.15
        warmed = await asyncio.gather(*(call(r,i,at+.15*(i//2),tag+"-warm")
                                         for i,r in enumerate(warm_rows)))
        if any(r["status"]!="OK" for r in warmed):
            return dict(status="BLOCKED_WARMUP",warmups=warmed,rows=[],summary=None)
        zero = monotonic()+.25
        rows = await asyncio.gather(*(call(r,i,zero+i/qps,tag,i<count,i%count)
                                     for i,r in enumerate(test)))
        # The follow-up uses the same Prefill/DV pair and full output contract.
        at = monotonic()+.25
        reuse = await asyncio.gather(*(call(test[i],i,at+i/qps,tag+"-reuse",False,i)
                                       for i in range(count)))
        after = await native.metrics(ses,plan)
    return dict(status="CORRECTNESS_ONLY",workload=src["workload"],split=src["split"],
                arrival="constant",arrival_seed=seed,qps=qps,zero=zero,rows=rows,warmups=warmed,
                summary=native.summarize(rows,zero),cancellation_replays=reuse,metrics_after=after,
                siblings_complete=all(r["status"]=="OK" for r in rows[count:]),
                all_cuts_observed=all(r.get("explicit_cancellation",{}).get("closed")
                                      for r in rows[:count]))


def main():
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--h-dv-ks",type=lambda s:tuple(map(int,s.split(","))))
    parser.add_argument("--h-policy",choices=POLICIES,default="rr")
    parser.add_argument("--h-fit",type=Path)
    parser.add_argument("--h-lock",type=Path)
    parser.add_argument("--h-digest")
    parser.add_argument("--h-tpot",type=float,default=10.)
    parser.add_argument("--h-burst",type=float,default=100.)
    parser.add_argument("--h-counts",default="")
    parser.add_argument("--h-cancel",action="store_true")
    parser.add_argument("--h-cancel-fresh-http",action="store_true",
                        help="Use fresh HTTP connections in the cancellation-only diagnostic.")
    opts, args = parser.parse_known_args()
    if "--help" in args:
        parser.print_help()
        return
    if opts.h_cancel_fresh_http and not opts.h_cancel:
        raise ValueError("Fresh HTTP is only a cancellation-control arm.")
    out = Path(option(args,"--out"))
    model = option(args,"--method")
    devices = option(args,"--gpus").split(",")
    layout = option(args,"--layouts")
    grid = [v.split(":") for v in opts.h_counts.split(",") if v]
    counts = [[w,float(q),int(n)] for w,q,n in grid]
    if (counts and ([(w,q) for w,q,_ in counts]!=[
            (w,float(q)) for w,q in (s.split(":") for s in option(args,"--workloads").split(","))]
            or any(n<2 or n>int(option(args,"--n")) for _,_,n in counts))):
        raise ValueError("A count must match each registered sweep point.")
    cfg = dict(ks=list(opts.h_dv_ks or ()),policy=opts.h_policy,
               fit=str(opts.h_fit) if opts.h_fit else None,
               fit_sha256=digest(opts.h_fit) if opts.h_fit else None,cancel=opts.h_cancel,
               cancel_fresh_http=opts.h_cancel_fresh_http,
               tpot=opts.h_tpot,burst=opts.h_burst,counts=counts)
    if (option(args,"--batch")!="8192" or "--apc" in args or "--prefill-batch" in args
            or option(args,"--graph","FULL_AND_PIECEWISE")!="FULL_AND_PIECEWISE"
            or option(args,"--observer","off")!="off"):
        raise ValueError("Serving uses the fixed Native Graph, APC-off and 8192-token contract.")
    if out.name.startswith("test_") and not opts.h_lock:
        raise ValueError("A held-out run requires a frozen selection.")
    source = sources()
    banks = {n.split(":")[0]:digest(Path(option(args,"--pools"))/
                                 f"{n.split(':')[0]}.{option(args,'--split','screen')}.json")
             for n in option(args,"--workloads").split(",")}
    if opts.h_lock:
        if digest(opts.h_lock)!=opts.h_digest:
            raise ValueError("The selection lock hash differs.")
        lock = read(opts.h_lock)
        arm = lock["arms"][out.name]
        if (arm["args"]!=args or arm["routing"]!=cfg or arm["banks"]!=banks
                or lock["source_sha256"]!=source or lock["sealed_epoch"]>=time()):
            raise ValueError("The held-out run differs from the frozen command or source.")
    fit = read(opts.h_fit) if opts.h_fit else {}
    if opts.h_dv_ks:
        count = len(opts.h_dv_ks)
        if (len(devices)<3 or not 1<=len(devices)-count<len(devices)
                or layout!=f"{len(devices)-count}p_{count}dv"
                or model not in SUPPORTED or not set(opts.h_dv_ks)<=SUPPORTED[model]):
            raise ValueError("Match one Native P/DV layout to its physical GPUs and supported K.")
        if opts.h_policy not in {"cross","rr","random","queue"} and not fit:
            raise ValueError("The calibrated policies require a pre-deployment model.")
        if opts.h_cancel and ("--batch-invariant" not in args or "--correctness-only" not in args):
            raise ValueError("Cancellation is a separate batch-invariant correctness probe.")
        if model=="ar" and ("--correctness-only" not in args or opts.h_policy!="cross"):
            raise ValueError("The routed Target AR arm is a correctness control.")
    elif opts.h_cancel:
        raise ValueError("Register the DV workers before checking heterogeneous cancellation.")
    write(out.with_suffix(".phase11.json"),dict(
        args=args,routing=cfg,banks=banks,source_sha256=source,lock_sha256=opts.h_digest,epoch=time()))
    own=Path(__file__).parent
    write(out.with_suffix(".phase11_source.json"),{
          name:(own/name).read_text(encoding="utf-8") for name in ("serve.py","routing.py")})
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys,"argv",[sys.argv[0],*args]))
        if opts.h_dv_ks:
            base = layout_engine.worker
            ks = dict(zip(devices[-len(opts.h_dv_ks):],opts.h_dv_ks,strict=True))
            def worker(a, physical, gpu, role, port):
                if role=="d":
                    spec_k = ks[gpu]
                    w = base(SimpleNamespace(**(vars(a)|{"k":spec_k})),physical,gpu,role,port)
                    return w|dict(phase11_worker_k=spec_k)
                return base(a,physical,gpu,role,port)|dict(phase11_worker_k=a.k)
            stack.enter_context(patch.object(layout_engine,"worker",worker))
        if opts.h_dv_ks or counts:
            stack.enter_context(patch.object(layout_engine.split,"split_cohort",cohort_hook(cfg,fit)))
        runtime.main()


if __name__ == "__main__":
    main()
