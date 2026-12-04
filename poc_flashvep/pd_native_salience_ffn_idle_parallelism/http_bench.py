"""Open-loop client and routing controls for native vLLM HTTP workers."""
import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,time
from uuid import uuid4

import aiohttp

from ..pd_prefill_acceleration_composability.benchmark import count_leaves,percentile,prompt_hash
from ..pd_prefill_acceleration_composability.nvlink import delta,snapshot
from ..pd_salience_asymmetric_prefill.selectors import choose_spans
from ..pd_tts_salience_workload_reduction.bench import branches,metric_snapshot,summarize,SLO
from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write


_PROCESS_TOKENIZER=None


def selector_process_init(model):
    global _PROCESS_TOKENIZER
    from transformers import AutoTokenizer
    _PROCESS_TOKENIZER=AutoTokenizer.from_pretrained(model,local_files_only=True)


def selector_process(row,mask,keep):
    return salience(row,mask,keep,_PROCESS_TOKENIZER)


def cached(usage):
    return ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")


def salience(row,mode,keep,tok):
    if mode=="off" or keep==1:
        return []
    if mode=="last_exact":
        return [(0,len(row["prompt"])-1)]
    if mode=="uniform":
        lo,hi=row["context_span"]
        spans=[(i,min(i+128,hi)) for i in range(lo,hi,128)]
        # Evenly distribute the omitted spans. This controls work, not quality.
        need=round((1-keep)*len(spans))
        return [spans[j] for j in range(len(spans)) if (j+1)*need//len(spans)>j*need//len(spans)]
    spans,_=choose_spans(row,128,keep,mode,tok)
    return spans


def apply_mask(payload,spans,stop=None):
    args=(payload.get("vllm_xargs") or {}).copy()
    if stop is not None:
        args["nsfi_prefix_export"]=1
        spans=[(l,min(stop,h)) for l,h in spans if l<stop]
    if spans:
        args["nsfi_ranges"]=",".join(f"{l}:{h}" for l,h in spans)
    if args:
        return dict(payload,vllm_xargs=args)
    return payload


def work_kind(body,kind):
    return dict(body,vllm_xargs={**(body.get("vllm_xargs") or {}),"nsfi_work_kind":kind})


def payload(row,fixed,salt=None):
    return dict(model="poc",prompt=row["prompt"],max_tokens=fixed or row["output_tokens"],temperature=0,
                seed=row["branch_seed"],top_p=1.,ignore_eos=bool(fixed),n=1,stream=True,
                stream_options={"include_usage":True},return_token_ids=True,cache_salt=salt)


async def complete(http,lane,body,ident):
    async with http.post(lane["url"]+"/v1/completions",json=body,headers={"x-request-id":ident}) as reply:
        if reply.status!=200:
            raise RuntimeError(f"HTTP {reply.status}: {(await reply.text())[:300]}")
        return await reply.json()


async def stage(http,lane,base,ident,record,spans,*,length=None,attach=None,export=True,kind=None):
    """Execute an ordinary native single-output prefill request."""
    body=dict(base,prompt=base["prompt"][:length],n=1,stream=False,stream_options=None,
              max_tokens=1,ignore_eos=True)
    body.pop("vllm_xargs",None)
    if kind:
        body=work_kind(body,kind)
    if export:
        # NIXL reverse import uses do_remote_decode plus remote data, without
        # claiming that the whole prompt is externally computed.
        body["kv_transfer_params"]={**(attach or {}),"do_remote_decode":True,"do_remote_prefill":False}
    apply_stop=len(body["prompt"]) if length is not None else None
    body=apply_mask(body,spans,apply_stop)
    record.update(submit=monotonic(),input=len(body["prompt"]),export=export,
                  remote_imported=attach.get("remote_num_tokens") if attach else None)
    out=await complete(http,lane,body,ident)
    record.update(ready=monotonic(),usage=out.get("usage"),cache_hit=cached(out.get("usage")))
    if not export:
        return None
    kv=out.get("kv_transfer_params")
    if not kv or not kv.get("do_remote_prefill") or not count_leaves(kv.get("remote_block_ids")):
        raise RuntimeError("Native worker did not return transferable KV")
    record.update(remote_tokens=kv.get("remote_num_tokens"),
                  block_count=count_leaves(kv.get("remote_block_ids")),
                  first_token_ids=(out.get("choices") or [{}])[0].get("token_ids"))
    return kv


def partial_descriptor(kv,cut):
    if cut%128 or kv.get("remote_num_tokens")!=cut:
        raise RuntimeError("NIXL descriptor does not cover the declared prefix")
    return dict(kv,nsfi_prefix_tokens=cut)


async def calibrate(args,rows,lanes,http):
    p=next(l for l in lanes if l["role"]=="p")
    d=next(l for l in lanes if l["role"]=="d")
    suite=[]
    tag=uuid4().hex[:12]
    spans=(128,256,512,1024,2048,4096)
    cuda_path=lane_env(d,"NSFI_CUDA_STEP_TRACE")
    for i,row in enumerate(rows[:6]):
        ident=f"{tag}-{i}"
        base=payload(row,16,ident)
        p_record={}
        k=await stage(http,p,base,ident+"-p",p_record,[])
        d_record={}
        branch=await branches(http,d,dict(base,kv_transfer_params=k),0,monotonic(),ident+"-d",d_record)
        times=branch[0]["times"]
        item=dict(p_ms=1000*(p_record["ready"]-p_record["submit"]),n=len(row["prompt"]),
                  decode_gaps=[b-a for a,b in zip(times,times[1:]) if b>a],prefixes={},resume={})
        for span in spans:
            if 2*span>=item["n"]:
                continue
            cold={}
            private=dict(base,cache_salt=f"{ident}-{span}")
            await stage(http,d,private,f"{ident}-cold-{span}",cold,[],
                        length=span,export=False,kind="background")
            item["prefixes"][span]=1000*(cold["ready"]-cold["submit"])
            resumed={}
            await stage(http,d,private,f"{ident}-resume-{span}",resumed,[],
                        length=2*span,export=False,kind="background")
            item["resume"][span]=dict(
                ms=1000*(resumed["ready"]-resumed["submit"]),
                cached_tokens=resumed["cache_hit"],
            )
        mono=monotonic()
        direct=await branches(http,d,work_kind(dict(base,cache_salt=f"{ident}-direct"),"deflection"),
                              0,mono,ident+"-direct",{})
        item["d_full_ttft_ms"]=direct[0]["times"][0]
        suite.append(item)
    complete=suite[1:]  # first request is a warm-up, not a tail lower bound
    cuda=[]
    prefix_cuda=[]
    if cuda_path and Path(cuda_path).is_file():
        for line in Path(cuda_path).read_text().splitlines():
            record=json.loads(line)
            relevant=[r for r in record["rows"] if tag in r["id"] and r["prompt_rows"]>0]
            if relevant:
                cuda.append(record["stream_enclosure_ms"])
                if any("-cold-" in r["id"] or "-resume-" in r["id"] for r in relevant):
                    prefix_cuda.append(dict(end=max(r["start"]+r["rows"] for r in relevant),
                                            ms=record["stream_enclosure_ms"]))
    return dict(scope="isolated native HTTP calibration",rows=suite,
                p_floor_ms_token=.6*min(r["p_ms"]/r["n"] for r in complete),
                p_ms_token=percentile([r["p_ms"]/r["n"] for r in complete],.5),
                d_ms_token=percentile([r["d_full_ttft_ms"]/r["n"] for r in complete],.5),
                d_tbt_p99=percentile([y for r in complete for y in r["decode_gaps"]],.99),
                d_step_enclosure_max_ms=max(cuda,default=None),
                d_step_enclosure_p99_ms=percentile(cuda,.99),
                d_prefix_cuda=prefix_cuda,
                d_native_sync="--no-async-scheduling" in d["cmd"],
                d_async_fence=lane_env(d,"NSFI_D_ASYNC_FENCE")=="1",
                d_step_samples=len(cuda),d_hard_quantum=int(lane_env(d,"NSFI_D_QUANTUM") or 0),
                d_cuda_trace=str(cuda_path) if cuda_path else None,
                quantum_max_ms={str(s):max(r["prefixes"][s] for r in complete)
                                for s in spans if all(s in r["prefixes"] for r in complete)},
                resume_max_ms={str(s):max(r["resume"][s]["ms"] for r in complete)
                               for s in spans if all(
                                   s in r["resume"] and r["resume"][s]["cached_tokens"] is not None
                                   and r["resume"][s]["cached_tokens"]>=s for r in complete)})


def lane_env(lane,key):
    for item in lane["cmd"]:
        if item.startswith(key+"="):
            return item.split("=",1)[1]
    return None


class Router:
    def __init__(self,args,lanes,http,tok,cal,executor=None):
        self.a,self.http,self.tok,self.cal=args,http,tok,cal
        self.executor=executor
        self.p=next((l for l in lanes if l["role"]=="p"),None)
        self.d=next((l for l in lanes if l["role"]=="d"),None)
        self.aggs=[l for l in lanes if l["role"]=="agg"]
        self.clamp=asyncio.Semaphore(args.p_cap or 100000)
        self.p_active={}
        self.active=defaultdict(int)
        self.pending=[]
        self.bg_busy=False
        self.bg_timeline=[]
        self.done=False
        self.guard_off=False
        self.orphan_tokens=0
        self.guard_events=[]
        self.guard_checks=defaultdict(int)
        self.issue_order=asyncio.Condition()
        self.next_ordinal=0
        self.fluid_pending=0
        self.loop_lag=[]

    def p_prediction(self,n):
        offered=sum(state["length"] for state in self.p_active.values())
        queued=sum(state["length"] for state in self.pending)
        return (offered+queued+n)*self.cal["p_ms_token"]

    def d_quiet(self):
        return self.d is not None and self.active[self.d["index"]]==0 and not self.bg_busy

    def guard_new(self,span,resume=False):
        if (self.guard_off or not self.d_quiet() or not self.p_active
            or self.orphan_tokens+span>self.a.pin_budget):
            self.guard_checks["no_quiet_queue_or_pin_budget"]+=1
            return False
        bucket="resume_max_ms" if resume else "quantum_max_ms"
        budget=self.cal.get(bucket,{}).get(str(span))
        step=self.d_step_budget(prefix_max=self.a.prefix_max)
        engine_bound=self.a.guard in ("engine","engine_quiet") and step is not None
        if resume and budget is None:
            # Without a demonstrated same-request CUDA cache hit, a resume
            # is a potential full redo and does not start.
            self.guard_checks["resume_not_calibrated"]+=1
            return False
        if engine_bound:
            if budget is None:
                return False
            protection=step
        else:
            protection=budget
        if protection is None:
            return False
        if self.a.guard=="engine_quiet" and engine_bound:
            # No ongoing D generation is allowed to coexist with this
            # optional work. Budget at most one measured native step against
            # initial D admission, not a future decoded-token deadline.
            if not self.d_serial_optional():
                return False
            passes=protection<=SLO["tbt_ms"]
            self.guard_checks["admission_budget_pass" if passes else "admission_budget_reject"]+=1
            return passes
        if protection+self.cal.get("d_tbt_p99",34)+3>SLO["tbt_ms"]:
            return False
        if engine_bound:
            # P completion is not a safety oracle. Native admission can pause
            # the bounded optional job on a foreground arrival.
            return True
        now=monotonic()
        return min((v["p_submit"]-now)*1000+v["length"]*self.cal["p_floor_ms_token"]
                   for v in self.p_active.values())>budget+3

    def d_step_budget(self,prefix_max=None,proxy=False):
        hard=int(lane_env(self.d,"NSFI_D_QUANTUM") or 0)
        if prefix_max is None:
            name="d_step_enclosure_p99_ms" if proxy else "d_step_enclosure_max_ms"
            measured=self.cal.get(name)
        else:
            relevant=[x for x in self.cal.get("d_prefix_cuda",[]) if x["end"]<=prefix_max]
            measured=max((x["ms"] for x in relevant),default=None)
            if max((x["end"] for x in relevant),default=0)<prefix_max:
                return None
        if not hard or self.cal.get("d_hard_quantum")!=hard or not measured:
            return None
        native_sync="--no-async-scheduling" in self.d["cmd"]
        if native_sync!=bool(self.cal.get("d_native_sync")):
            return None
        if (lane_env(self.d,"NSFI_D_ASYNC_FENCE")=="1")!=bool(self.cal.get("d_async_fence")):
            return None
        # The worker has its own foreground gate. Budget conservatively for
        # two already-submitted steps and keep CUDA and HTTP bounds separate.
        return measured if native_sync or (not proxy and self.d_serial_optional()) else 2*measured

    def d_serial_optional(self):
        return ("--no-async-scheduling" in self.d["cmd"]
                or lane_env(self.d,"NSFI_D_ASYNC_FENCE")=="1")

    def should_deflect(self,n):
        # Whole requests, not speculative D background work. Once assigned to D,
        # native chunked prefill owns admission and decode interleaving.
        if not self.d_quiet():
            return False
        # The proxy predicts a service quantile, then must pass the observed
        # end-to-end safety gate. Do not use this estimate for optional work.
        budget=self.d_step_budget(proxy=True)
        cmd=self.d["cmd"]
        if budget is None:
            try:
                chunk=int(cmd[cmd.index("--long-prefill-token-threshold")+1])
            except ValueError:
                return False
            budget=self.cal.get("quantum_max_ms",{}).get(str(chunk))
        if budget is None or budget+self.cal.get("d_tbt_p99",34)+3>SLO["tbt_ms"]:
            return False
        return self.p_prediction(n)>n*self.cal["d_ms_token"]+self.a.deflect_min_gain

    async def bg(self):
        while not self.done:
            await asyncio.sleep(.001)
            if not self.pending:
                continue
            r=next((x for x in self.pending if not x["claimed"]
                    and not x.get("bg_error") and x.get("progress",0)<x["max_prefix"]),None)
            if r is None:
                continue
            cap=r["max_prefix"]
            old=r.get("progress",0)
            if not self.guard_new(self.a.prefix_step,resume=old>0):
                continue
            nextcut=cap if self.a.resident and old else min(old+self.a.prefix_step,cap)
            emit=not r.get("ready_kv") or nextcut==cap
            if emit and self.orphan_tokens+nextcut>self.a.pin_budget:
                continue
            self.bg_busy=True
            trace=dict(id=r["id"],event="d_quantum",progress_before=old,progress_after=nextcut,
                       export=emit,d_active=self.active[self.d["index"]],
                       p_ids=[*self.p_active],start=monotonic())
            r["background"].append(trace)
            self.bg_timeline.append(trace)
            job=None
            claimed=None
            try:
                job=asyncio.create_task(stage(
                    self.http,self.d,r["body"],r["id"]+f"-bg{nextcut}",
                    trace,r["spans"],length=nextcut,export=emit,kind="background",
                ))
                if self.a.resident:
                    claimed=asyncio.create_task(r["claim"].wait())
                    await asyncio.wait((job,claimed),return_when=asyncio.FIRST_COMPLETED)
                    if not job.done():
                        # The native HTTP handler aborts a disconnected RPC.
                        # This node can still have queued or just-finished work.
                        job.cancel()
                        await asyncio.gather(job,return_exceptions=True)
                        trace["cancelled_on_p_claim"]=True
                        continue
                kv=await job
                if old and (trace["cache_hit"] is None or trace["cache_hit"]<old):
                    trace["resume_miss"]=True
                    self.guard_off=True
                else:
                    trace["resume_reused_tokens"]=old
                r["progress"]=nextcut
                if r["claimed"]:
                    trace["discarded"]=True
                    if kv:
                        self.orphan_tokens+=kv["remote_num_tokens"]
                elif kv:
                    if r.get("ready_kv"):
                        self.orphan_tokens+=r["ready_kv"]["remote_num_tokens"]
                    r["ready_kv"]=kv
                trace["completed"]=True
                # A resumed chunk may be longer than the first isolated RPC
                # because of its prefix context. Charge all observed overhead.
                deadline=SLO["tbt_ms"]-self.cal["d_tbt_p99"]-3
                if (self.a.guard=="http" or self.d_step_budget(self.a.prefix_max) is None) and (
                    1000*(monotonic()-trace["start"])>deadline
                ):
                    trace["guard_trip"]=True
                    self.guard_events.append(dict(id=r["id"],kind="budget_overrun"))
                    self.guard_off=True
            except Exception as exc:
                r["bg_error"]=str(exc)[:350]
                trace["error"]=r["bg_error"]
                self.guard_events.append(dict(id=r["id"],kind="error",error=r["bg_error"]))
                self.guard_off=True
            finally:
                if claimed:
                    claimed.cancel()
                    await asyncio.gather(claimed,return_exceptions=True)
                trace["end"]=monotonic()
                self.bg_busy=False

    async def emit(self,lane,body,scheduled,ident,out):
        self.active[lane["index"]]+=1
        try:
            return await branches(self.http,lane,body,0,scheduled,ident,out)
        finally:
            self.active[lane["index"]]-=1

    async def selector(self,row,ordinal):
        if self.a.selector_executor=="inline":
            return salience(row,self.a.mask,self.a.keep,self.tok)
        try:
            if self.executor is not None:
                return await asyncio.get_running_loop().run_in_executor(
                    self.executor,selector_process,row,self.a.mask,self.a.keep
                )
            return await asyncio.to_thread(salience,row,self.a.mask,self.a.keep,self.tok)
        finally:
            # Match the dispatch order of the inline arm. A prompt of a
            # different length must not change the first P admissions.
            async with self.issue_order:
                await self.issue_order.wait_for(lambda:self.next_ordinal==ordinal)
                self.next_ordinal+=1
                self.issue_order.notify_all()

    async def probe_loop(self):
        while not self.done:
            t=monotonic()
            await asyncio.sleep(.002)
            self.loop_lag.append(max(0.,(monotonic()-t)*1000-2.))

    async def request(self,row,ordinal,scheduled,tag):
        await asyncio.sleep(max(0,scheduled-monotonic()))
        ident=f"{tag}-{ordinal}-{row['id']}"
        n=len(row["prompt"])
        out=dict(id=row["id"],request_tag=ident,task=row["task"],scheduled=scheduled,sent=monotonic(),
                 input_tokens=n,original_input_tokens=n,prompt_sha256=row["prompt_sha256"],
                 branches=[],status="FAILED",path="native",lanes=[],background=[])
        reserved=False
        try:
            begin=monotonic()
            spans=await self.selector(row,ordinal)
            # Request-local salt forbids cross-request APC. Incremental optional
            # calls reuse only this same request's native cache.
            fixed=self.a.fixed or row.get("replayed_output_tokens",0)
            base=payload(row,fixed,ident)
            body=apply_mask(base,spans)
            out.update(selection_ms=1000*(monotonic()-begin),skip_rows=sum(h-l for l,h in spans))
            if self.aggs:
                lane=min(self.aggs,key=lambda x:(self.active[x["index"]],(x["index"]-ordinal)%len(self.aggs)))
                out.update(path="agg",lanes=[out_d:={}])
                out["branches"]=await self.emit(lane,body,scheduled,ident,out_d)
            elif self.a.strategy=="d_direct" or (self.a.strategy=="kairos_proxy" and self.should_deflect(n)):
                out.update(path="whole_deflection",lanes=[out_d:={}])
                kind="whole_suffix" if self.a.pause_deflection else "deflection"
                out["branches"]=await self.emit(self.d,work_kind(body,kind),scheduled,ident,out_d)
            else:
                state=dict(id=ident,length=n,body=base,spans=spans,claimed=False,background=out["background"],
                           claim=asyncio.Event(),max_prefix=min(self.a.prefix_max,((n-1)//128)*128))
                self.pending.append(state)
                async with self.clamp:
                    state["claimed"]=True
                    state["claim"].set()
                    self.pending.remove(state)
                    kv=state.get("ready_kv")
                    if self.a.strategy=="prefix_exact":
                        self.active[self.d["index"]]+=1
                        try:
                            if self.a.prefix_checkpoint:
                                early={}
                                await stage(self.http,self.d,base,ident+"-checkpoint-d",early,spans,
                                            length=self.a.prefix_step,export=False,kind="background")
                                out["background"].append(early)
                            kv=await stage(self.http,self.d,base,ident+"-pre-d",out_d:={},spans,
                                           length=self.a.prefix_max,
                                           kind="background" if self.a.prefix_checkpoint else None)
                            if self.a.prefix_checkpoint and (out_d["cache_hit"] or 0)<self.a.prefix_step:
                                raise RuntimeError("Checkpoint control did not exercise native APC resume")
                            out["background"].append(out_d)
                        finally:
                            self.active[self.d["index"]]-=1
                    cut=None
                    if self.a.strategy=="fluid_exact":
                        cut=n-self.a.prefix_max
                    elif self.a.strategy=="fluidtoken_proxy" and self.d_quiet() and not self.fluid_pending:
                        # A suffix is donated only when a needy P queue exists.
                        pressure=self.p_prediction(n)
                        bound=self.d_step_budget(proxy=True)
                        protected=bound is not None and bound+self.cal["d_tbt_p99"]+3<=SLO["tbt_ms"]
                        if self.a.fluid_fenced:
                            protected=(self.d_step_budget() is not None
                                       and self.d_serial_optional()
                                       and 0<self.a.prefix_max<=512)
                        if pressure>self.a.fluid_pressure and self.p_active and protected:
                            cut=n-self.a.prefix_max
                            self.fluid_pending+=1
                            reserved=True
                    if cut is not None:
                        cut=(cut//128)*128
                        if not 0<cut<n:
                            raise ValueError("Invalid causal cut")
                    p_phase={}
                    self.p_active[ident]=dict(length=cut or n,p_submit=monotonic())
                    try:
                        out.update(path="reverse_prefix" if kv else "fluid_suffix" if cut else "native",
                                   p_phase=p_phase)
                        first=await stage(self.http,self.p,base,ident+"-p",p_phase,spans,
                                          length=cut,attach=kv,
                                          kind="donor" if self.a.matched_donor else None)
                    finally:
                        self.p_active.pop(ident,None)
                    if cut:
                        first=partial_descriptor(first,cut)
                    out["reused_d_tokens"]=(p_phase["cache_hit"] or 0) if kv else 0
                    if kv and out["reused_d_tokens"]<kv["remote_num_tokens"]:
                        raise RuntimeError("Foreground P did not confirm the advertised native prefix")
                out.update(lanes=[out_d:={}])
                decode=dict(body,kv_transfer_params=first)
                if cut and self.a.fluid_fenced:
                    decode=work_kind(decode,"whole_suffix")
                elif cut and not self.a.suffix_unbounded:
                    decode=work_kind(decode,"bounded_suffix")
                out["branches"]=await self.emit(self.d,decode,scheduled,ident,out_d)
            out["status"]="OK"
        except Exception as exc:
            out["error"]=str(exc)[:500]
        finally:
            if reserved:
                self.fluid_pending-=1
        out["done"]=monotonic()
        return out


async def run(args,rows,ready,cal):
    lanes=ready["lanes"]
    tok=None
    if args.mask=="last_exact" and any(
        lane_env(lane,"NSFI_FFN_LAYERS")!="1" for lane in lanes if lane["role"] in ("agg","p")
    ):
        raise ValueError("Exact-last control requires exactly one configured FFN layer")
    if args.mask not in ("off","uniform","last_exact") and args.selector_executor!="process":
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=240)) as http:
        if args.calibrate:
            return await calibrate(args,rows,lanes,http)
        pool=None
        if args.selector_executor=="process":
            pool=ProcessPoolExecutor(max_workers=2,mp_context=get_context("spawn"),
                                     initializer=selector_process_init,initargs=(args.model,))
            # Start the CPU tokenizer processes before the offered trace.
            # Warm-up input is not served or used to adapt the policy.
            await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(
                pool,selector_process,rows[0],"off",1.) for _ in range(2)))
        router=Router(args,lanes,http,tok,cal,pool)
        urls=[(l["role"],l["url"]) for l in lanes]
        uuids=[g for lane in lanes for g in lane["uuids"]]
        metrics0=await metric_snapshot(http,urls)
        link0=snapshot(uuids)
        zero=monotonic()+.1
        tag=uuid4().hex[:12]
        bg=asyncio.create_task(router.bg()) if args.strategy=="ahead" else None
        loop_probe=asyncio.create_task(router.probe_loop()) if args.probe_loop else None
        try:
            result=await asyncio.gather(*(router.request(r,i,zero+args.scale*r["at_s"],tag)
                                          for i,r in enumerate(rows)))
        finally:
            router.done=True
            if bg:
                await bg
            if loop_probe:
                await loop_probe
            if pool:
                pool.shutdown(wait=True,cancel_futures=True)
        link1=snapshot(uuids)
        metrics1=await metric_snapshot(http,urls)
    return dict(scope="MEASURED_ONLINE_SCREEN",args={k:v for k,v in vars(args).items() if isinstance(v,(str,float,int))},
                manifest_sha256=sha(args.manifest),server_sha256=sha(args.ready),model_revision=Path(args.model).name,
                gpu_uuids=uuids,zero=zero,summary=summarize(result,zero),rows=result,
                background=router.bg_timeline,orphan_tokens=router.orphan_tokens,
                guard_events=router.guard_events,guard_checks=dict(router.guard_checks),metrics_before=metrics0,
                loop_wakeup_lag_ms=dict(n=len(router.loop_lag),p95=percentile(router.loop_lag,.95),
                                        p99=percentile(router.loop_lag,.99),max=max(router.loop_lag,default=None)),
                metrics_after=metrics1,nvlink_delta_kib=delta(link0,link1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--model",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--fixed",type=int,default=16)
    p.add_argument("--replay-lengths",type=Path,
                   help="Freeze per-request decode counts to one independent natural reference.")
    p.add_argument("--scale",type=float,default=1)
    p.add_argument("--keep",type=float,default=.5)
    p.add_argument("--mask",choices=("off","uniform","bm25","random","recency","last_exact"),default="off")
    p.add_argument("--strategy",choices=("native","ahead","prefix_exact","fluid_exact","fluidtoken_proxy","kairos_proxy","d_direct"),
                   default="native")
    p.add_argument("--prefix-step",type=int,default=256)
    p.add_argument("--prefix-max",type=int,default=1024)
    p.add_argument("--prefix-checkpoint",action="store_true",
                   help="Correctness-only reverse split through two native D checkpoints.")
    p.add_argument("--p-cap",type=int,default=0)
    p.add_argument("--guard",choices=("http","engine","engine_quiet"),default="http")
    p.add_argument("--resident",action="store_true",
                   help="Publish a checkpoint, then let native bounded chunks resume in one RPC.")
    p.add_argument("--pin-budget",type=int,default=16384)
    p.add_argument("--matched-donor",action="store_true")
    p.add_argument("--suffix-unbounded",action="store_true",
                   help="Correctness diagnostic: use the ordinary native D chunk policy.")
    p.add_argument("--fluid-fenced",action="store_true",help="Fence the single whole suffix against D foreground.")
    p.add_argument("--selector-executor",choices=("inline","thread","process"),default="inline")
    p.add_argument("--probe-loop",action="store_true")
    p.add_argument("--pause-deflection",action="store_true",
                   help="Foreground-first alternative: pause whole deflections during existing decode.")
    p.add_argument("--deflect-min-gain",type=float,default=30.,help="Minimum predicted TTFT savings in ms.")
    p.add_argument("--fluid-pressure",type=float,default=1000.,help="Predicted P pressure needed to offer a bounded suffix, in ms.")
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--calibration-file",type=Path)
    a=p.parse_args()
    if a.strategy in ("ahead","fluidtoken_proxy","kairos_proxy") and not a.calibration_file:
        p.error("Adaptive policies require separately measured calibration.")
    if a.strategy=="ahead" and not a.p_cap:
        p.error("An arrived FIFO queue with a matched cap is required.")
    if a.resident and (a.strategy!="ahead" or a.guard=="http"):
        p.error("Resident background needs the guarded native engine.")
    if a.suffix_unbounded and a.strategy!="fluid_exact":
        p.error("Unbounded suffix is only admitted in the correctness control")
    if a.prefix_checkpoint and (a.strategy!="prefix_exact" or a.prefix_step>=a.prefix_max):
        p.error("Checkpoint control requires two strictly increasing reverse prefix boundaries")
    if a.fluid_fenced and a.strategy not in ("fluidtoken_proxy","fluid_exact"):
        p.error("Suffix fencing is only used by the partial-suffix arms")
    if a.strategy in ("ahead","prefix_exact","fluid_exact","fluidtoken_proxy") and (
        not 0<a.prefix_step<=a.prefix_max or a.prefix_step%128 or a.prefix_max%128
    ):
        p.error("Native KV publication requires positive, 128-token-aligned cuts.")
    ready=json.loads(a.ready.read_text())
    if a.pause_deflection:
        d=next((lane for lane in ready["lanes"] if lane["role"]=="d"),None)
        flag="--max-num-batched-tokens"
        if (a.strategy not in ("d_direct","kairos_proxy") or not d
            or flag not in d["cmd"] or int(d["cmd"][d["cmd"].index(flag)+1])>128):
            p.error("The whole-prefill pause control needs a fixed native D batch cap of at most 128.")
    rows=json.loads(a.manifest.read_text())["rows"][:a.count]
    if len({r["id"] for r in rows})!=len(rows) or any(r["prompt_sha256"]!=prompt_hash(r["prompt"]) for r in rows):
        p.error("Frozen workload mismatch.")
    if a.replay_lengths:
        ref=load_gzip(a.replay_lengths)
        if a.fixed or ref["manifest_sha256"]!=sha(a.manifest) or ref["args"].get("fixed")!=0:
            p.error("Equal-work replay requires the matching natural reference and --fixed 0.")
        lengths={r["id"]:len(r["branches"][0]["token_ids"])
                 for r in ref["rows"] if r["status"]=="OK" and r["branches"]}
        if any(lengths.get(r["id"],0)<1 for r in rows):
            p.error("A reference decode count is missing.")
        rows=[dict(r,replayed_output_tokens=lengths[r["id"]]) for r in rows]
    begin=time()
    value=asyncio.run(run(a,rows,ready,json.loads(a.calibration_file.read_text()) if a.calibration_file else {}))
    value.update(start_epoch=begin,end_epoch=time())
    if a.replay_lengths:
        value["replay_source_sha256"]=sha(a.replay_lengths)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.calibrate:
        write(a.out,value)
        print("CALIBRATION",a.out,flush=True)
        return
    with gzip.open(a.out,"xt",encoding="utf8") as f:
        json.dump(value,f,separators=(",",":"))
    print(json.dumps(value["summary"]),flush=True)
    if value["summary"]["completed"]==0:
        raise SystemExit(2)


if __name__=="__main__":
    main()
