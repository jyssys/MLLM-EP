"""Two-GPU online executor with a FIFO P queue and decode-first resumable D work."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import sleep
import traceback

import torch

from .cooperative import CausalChunkJob, PackedSpanJob, SpanJob, Work, full_handoff, integrate, reference_work
from .model import ceil_page, now
from .selectors import choose_spans
from ..pd_prefill_acceleration_composability.benchmark import percentile


def accumulate(dst, src, previous):
    dst.add(src.projection_rows-previous[0],src.pairs-previous[1],src.ffn_neuron_rows-previous[2])


def snapshot(work):
    return work.projection_rows, work.pairs, work.ffn_neuron_rows


@dataclass
class Request:
    row: dict
    scheduled: float
    record: dict
    pieces: list = field(default_factory=list)
    estimate: object = None
    spans: deque | None = None
    job: object = None
    paused: bool = False
    claimed: bool = False
    held_bytes: int = 0
    dwork: Work = field(default_factory=Work)
    complete_work: Work = field(default_factory=Work)
    used_work: Work = field(default_factory=Work)
    chain_store: object = None
    chain_low: set = field(default_factory=set)
    prepared_prompt: list | None = None
    prepared_positions: list | None = None
    draft_selection: object = None


BACKGROUND = ("exact","asym","chain")


@dataclass
class DecodeState:
    request: Request
    n: int
    cap: int
    first_position: int | None = None
    ids: list = field(default_factory=list)
    times: list = field(default_factory=list)


class Pipeline:
    def __init__(self,p,d,tok,options):
        self.p,self.d,self.tok,self.o=p,d,tok,options
        self.q,self.ready=deque(),deque()
        self.timeline,self.requests=[],[]
        self.cv=Condition()
        self.stop,self.error=False,None
        self.input_done,self.p_done=False,False
        self.p_active,self.p_floor_end=None,0
        self.d_current=None
        self.d_issuing=None
        self.cut_draft=None
        self.layer_draft=None
        self.draft_store=None
        self.max_bg_bytes=0
        self.primed=0
        self.max_decode_batch=0
        self.decode_batches=[]
        self.background_graphs={}

    def trace(self,name,request=None,**values):
        self.timeline.append(dict(event=name,t=now(),id=request.row["id"] if request else None,**values))

    def safe_thread(self,target):
        try:
            target()
        except BaseException:
            with self.cv:
                self.error=traceback.format_exc()
                self.stop=True
                self.cv.notify_all()

    def select(self,r):
        t=now()
        value,_=choose_spans(r.row,self.o["span"],self.o["keep"],"bm25",self.tok)
        if self.o["bg_graph"] and self.o["variant"]=="asym":
            value=[(l,h) for l,h in value if h-l==self.o["span"]]
        end=now()
        # Within the FIFO head, later non-salient spans remove more P causal pairs.
        limit=self.o["max_groups"]*self.o["group_spans"] if self.o["variant"]=="asym" else 0
        return list(reversed(value))[:limit or None],t,end

    def worker_ready(self):
        with self.cv:
            self.primed+=1
            self.cv.notify_all()
            self.cv.wait_for(lambda:self.stop or hasattr(self,"origin"))

    def prefill(self):
        with torch.inference_mode(), torch.cuda.device(self.p.device), torch.cuda.stream(torch.cuda.Stream(self.p.device)):
            if self.o["prime_workers"]:
                self.p.prefill(self.sample[:1024],16)
                torch.cuda.current_stream(self.p.device).synchronize()
            self.worker_ready()
            while True:
                with self.cv:
                    self.cv.wait_for(lambda:self.stop or (self.q and len(self.ready)<self.o["inflight"])
                                     or (self.input_done and not self.q))
                    if self.stop or (self.input_done and not self.q):
                        self.p_done=True
                        self.cv.notify_all()
                        return
                    r=self.q.popleft()
                    r.claimed=True
                    if r.draft_selection is not None and r.draft_selection.done():
                        r.prepared_prompt,r.prepared_positions,r.record["draft_selection_done"]=r.draft_selection.result()
                    prepared_prompt=r.prepared_prompt
                    use=list(r.pieces)
                    r.pieces.clear()
                    plan_count=r.record.get("planned_span_count")
                    if r.estimate is not None and r.estimate.done():
                        low,t,end=r.estimate.result()
                        if self.o["variant"]=="asym":
                            plan_count=len(low)
                        r.record.update(estimate_start=t,estimate_done=end,planned_span_count=plan_count)
                    r.record["state_at_claim"]={"completed":len(use),"planned":plan_count,
                                                "unfinished_layers":r.job.cursor if r.job is not None else 0}
                    if r.job is not None and self.d_issuing is not r:
                        r.job=None
                        r.record.pop("active_reserved",None)
                        if self.d_current is r:
                            self.d_current=None
                    if use:
                        r.used_work=Work()
                        accumulate(r.used_work,r.complete_work,(0,0,0))
                    self.p_active=r
                    r.record["p_start"]=now()
                    useful=sum(x.hi-x.lo for x in use)
                    n=len(r.row["prompt"])
                    # Conservative calibrated host guard, not an oracle or hard preemption.
                    guarded_rows=len(prepared_prompt) if prepared_prompt is not None else n-useful
                    self.p_floor_end=now()+self.o["p_floor_ms_token"]*max(1,guarded_rows)
                    self.trace("p_start",r,queue=len(self.q),published_spans=len(use))
                    self.cv.notify_all()
                row=r.row
                cap=self.o["fixed"] or row["output_tokens"]
                ids=row["prompt"]
                n_live=n
                positions=None
                if self.o["variant"]=="sp_d" and prepared_prompt is not None:
                    ids=prepared_prompt
                    n_live=len(ids)
                    positions=r.prepared_positions
                elif self.o["variant"]=="sp_p":
                    from ..pd_tts_salience_workload_reduction.salience import choose
                    start=now()
                    if self.layer_draft is None:
                        scored=self.cut_draft.score(row,self.o["lookahead"],0)["score"]
                    else:
                        from .layer_draft import DraftJob
                        job=DraftJob(self.layer_draft,ids,self.o["lookahead"])
                        while not job.step(1):
                            pass
                        scored=job.result()
                        del job
                    compressed=choose(row,self.o["sp_keep"],"span",scored)
                    ids=compressed["prompt"]
                    n_live=len(ids)
                    if self.o["sp_position_original"]:
                        positions=compressed["kept_original_positions"]
                    r.record["actual_draft_wall_ms"]=now()-start
                reduce_p=self.o["variant"]=="p_ffn" or (self.o["variant"]=="chain" and self.o["chain_p_reduce"])
                late=0
                low_rows=[]
                if reduce_p:
                    t=now()
                    if self.o["variant"]=="chain" and r.estimate.done():
                        chosen,_,_=r.estimate.result()
                    else:
                        chosen,_=choose_spans(row,self.o["span"],self.o["keep"],"bm25",self.tok)
                    low_rows=[j for l,h in chosen for j in range(l,h)]
                    late=self.o["chain_skip"] if self.o["variant"]=="chain" else 9
                    r.record["selection_ms"]=now()-t
                if use:
                    hand=integrate(self.p,ids,cap,use,self.o["recovery"] if self.o["variant"]=="asym" else 0,
                                   self.o["rule"],low_rows=low_rows,late_skip=late)
                elif reduce_p:
                    layers=set(range(len(self.p.layers)-late,len(self.p.layers)))
                    hand=full_handoff(self.p,ids,cap,skip=layers,low_rows=low_rows)
                    hand.work.ffn_neuron_rows-=len(low_rows)*late*self.p.intermediate
                else:
                    hand=full_handoff(self.p,ids,cap,positions=positions)
                if positions is not None:
                    hand.original_next_position=n
                torch.cuda.current_stream(self.p.device).synchronize()
                with self.cv:
                    if not hand.pieces:
                        r.used_work=Work()
                    r.record.update(p_end=now(),input_tokens_target=n_live,
                                    fallback=self.o["variant"] in BACKGROUND and not hand.pieces,
                                    draft_fallback=self.o["variant"]=="sp_d" and prepared_prompt is None,
                                    draft_used=prepared_prompt is not None,
                                    fallback_policy="p_ffn" if reduce_p else "native_full",
                                    reuse_pieces=len(hand.pieces),reuse_rows=hand.used_base_rows,recovery_rows=hand.recovered,
                                    d_to_p_bytes=hand.d_to_p_bytes,p_to_d_bytes=hand.p_to_d_bytes,
                                    first_logit_id=int(hand.logits.argmax().item()),
                                    native_work=reference_work(self.p,n).dict(self.p),p_work=hand.work.dict(self.p))
                    # Keep only the original local pieces actually used at D.
                    if self.o["variant"]!="chain":
                        r.held_bytes=sum(x.bytes for x in hand.pieces)
                    self.ready.append((r,hand))
                    self.p_active=None
                    self.trace("decode_ready",r,ready=len(self.ready))
                    self.cv.notify_all()
                del hand,use

    def d_step_plan(self):
        """Called under the lock. No work uses a not-yet-arrived request."""
        o=self.o
        if o["variant"] not in (*BACKGROUND,"sp_d") or not o["background_enabled"] or not self.q or self.p_active is None:
            return None
        if self.p_floor_end-now() < o["quantum_cap_ms"]+o["guard_ms"]:
            return None
        if o["variant"]=="sp_d":
            from .layer_draft import DraftJob
            for r in list(self.q)[:o["lookahead_requests"]]:
                if r.claimed:
                    raise RuntimeError("Draft saw a claimed request.")
                if r.draft_selection is not None or len(r.row["prompt"])>o["draft_max_input"]:
                    continue
                new=r.job is None
                need=DraftJob.bytes_for(self.layer_draft,len(r.row["prompt"]),o["lookahead"]) if new else 0
                live=sum(x.held_bytes for x in self.requests)
                if live+need>o["bg_bytes"]:
                    return None
                if new:
                    r.held_bytes+=need
                    r.record["active_reserved"]=need
                    self.max_bg_bytes=max(self.max_bg_bytes,live+need)
                pause=r.paused
                r.paused=False
                self.d_current=self.d_issuing=r
                return r,new,pause,self.p_active.row["id"],len(self.q)
            return None
        for r in list(self.q)[:o["lookahead_requests"]]:
            if r.claimed:
                raise RuntimeError("Claimed request remained in FIFO.")
            if r.spans is None:
                if o["variant"]=="exact":
                    r.spans=deque([(0,min(o["prefix"],len(r.row["prompt"])-1))])
                    r.record["planned_span_count"]=1
                elif o["variant"]=="chain":
                    if not r.estimate.done():
                        return None
                    low,t,end=r.estimate.result()
                    r.chain_low={j for lo,hi in low for j in range(lo,hi)}
                    limit=min(o["prefix"],len(r.row["prompt"])-1)
                    size=o["chain_chunk"]
                    r.spans=deque((lo,min(lo+size,limit)) for lo in range(0,limit,size))
                    r.record.update(estimate_start=t,estimate_done=end,planned_span_count=len(r.spans))
                else:
                    if not r.estimate.done():
                        return None
                    spans,t,end=r.estimate.result()
                    r.record.update(estimate_start=t,estimate_done=end,planned_span_count=len(spans))
                    r.spans=deque(spans)
            # Proceed to the next already-arrived request only once all bounded
            # work for the earlier one has completed. P admission stays FIFO.
            if r.job is not None or r.spans:
                break
        else:
            return None
        selected=[]
        if r.job is None:
            k=min(o["group_spans"],len(r.spans)) if o["variant"]=="asym" else 1
            selected=list(r.spans)[:k]
            core=sum(h-l for l,h in selected)
            unit=2*2*self.d.hk*self.d.dh*len(self.d.layers)
            # Up to two copies of the active group at publication.
            live=sum(x.held_bytes for x in self.requests)
            chain=o["variant"]=="chain"
            need=(0 if r.chain_store is not None else
                  unit*ceil_page(min(o["prefix"],len(r.row["prompt"])-1))) if chain else 2*unit*core
            if live+need>o["bg_bytes"]:
                return None
            r.held_bytes+=need
            r.record["active_reserved"]=need
            self.max_bg_bytes=max(self.max_bg_bytes,live+need)
            for _ in range(k):
                r.spans.popleft()
        prior_pause=r.paused
        r.paused=False
        self.d_current=r
        self.d_issuing=r
        return (r,selected,prior_pause,self.p_active.row["id"],len(self.q))

    def finish(self,state,reason):
        r=state.request
        r.record.update(output_ids=state.ids,token_ms=state.times,finish=reason,d_end=now())
        with self.cv:
            self.trace("decode_end",r,out=len(state.ids))
            self.cv.notify_all()

    def emit(self,state,token):
        if not self.o["fixed"] and token in self.d.eos:
            self.finish(state,"stop")
            return False
        state.ids.append(token)
        state.times.append(now())
        if len(state.ids)==state.cap:
            self.finish(state,"fixed" if self.o["fixed"] else "length")
            return False
        return True

    def d_loop(self):
        stream=torch.cuda.Stream(self.d.device)
        with torch.inference_mode(),torch.cuda.device(self.d.device),torch.cuda.stream(stream):
            if self.o["prime_workers"]:
                exact=SpanJob(self.d,self.sample,0,min(self.o["prefix"],len(self.sample)-1))
                spans=[(i,min(i+self.o["span"],len(self.sample))) for i in range(
                    0,min(len(self.sample),self.o["span"]*self.o["group_spans"]),self.o["span"])]
                packed=PackedSpanJob(self.d,self.sample,spans,thin=self.o["thin"],halo=self.o["halo"])
                priming=[exact,packed]
                if self.o["variant"]=="chain":
                    store=self.d.allocate(self.o["prefix"])
                    priming.append(CausalChunkJob(self.d,self.sample,0,self.o["chain_chunk"],store,
                                                  set(range(16,128)),self.o["chain_skip"]))
                for span in priming:
                    while not span.step(self.o["quantum_layers"]):
                        pass
                del priming,exact,packed,span
                v,cache=self.d.prefill(self.sample[:1024],16)
                self.d.generate(v,cache,1024,4,True)
                stream.synchronize()
                del v,cache
            graph=None
            running={}
            if self.o["variant"]=="sp_d":
                from .layer_draft import DraftJob
                prompt=self.sample[:self.o["draft_max_input"]]
                if self.o["reserve_draft"]:
                    self.draft_store=self.layer_draft.allocate(len(prompt)+self.o["lookahead"])
                primed=DraftJob(self.layer_draft,prompt,self.o["lookahead"],self.draft_store)
                while not primed.step(1):
                    pass
                primed.result()
                stream.synchronize()
                del primed
            if self.o["decode_slots"]:
                from .decode_graph import GraphDecode
                graph=GraphDecode(self.d,self.decode_capacity,self.o["decode_slots"])
                graph.prepare()
            if self.o["bg_graph"] and self.o["variant"] in ("exact","asym"):
                from .background_graph import SpanGraph
                width=self.o["prefix"] if self.o["variant"]=="exact" else self.o["span"]
                count=1 if self.o["variant"]=="exact" else self.o["group_spans"]
                for j in range(1,count+1):
                    engine=SpanGraph(self.d,width,j,self.o["quantum_layers"],self.o["thin"] if
                                     self.o["variant"]=="asym" else 0)
                    engine.prepare()
                    self.background_graphs[j]=engine
                self.graph_worker_check()
            self.worker_ready()
            while True:
                with self.cv:
                    if self.stop or (self.p_done and not self.ready and not running):
                        return
                    admissions=[]
                    if self.ready and (graph is None or len(running)<graph.slots):
                        # Limit Handoff work between steps of installed sequences.
                        free=[i for i in range(graph.slots if graph else 1) if i not in running]
                        for slot in free[:1] if running else free:
                            if not self.ready:
                                break
                            r,hand=self.ready.popleft()
                            admissions.append((slot,r,hand))
                            self.trace("decode_start",r,slot=slot)
                        active=self.d_current
                        if active and active.job is not None and not active.claimed and not active.paused:
                            active.paused=True
                            active.record["pauses"]+=1
                            self.trace("pause",active,layers=active.job.cursor,admission=r.row["id"])
                        self.cv.notify_all()
                    if admissions or running:
                        selection=None
                    else:
                        selection=self.d_step_plan()
                        if not selection:
                            self.cv.wait(timeout=.001)
                            continue
                        request,_,resume,p_id,qlen=selection
                        if resume:
                            request.record["resumes"]+=1
                            self.trace("resume",request,layers=request.job.cursor)
                        self.trace("bg_start",request,p_request=p_id,queue=qlen,ready=0)
                        self.trace("dispatch_guard",request,p_floor_remaining_ms=self.p_floor_end-now())
                if admissions or running:
                    # Only one D loop admits requests and launches work. Optional D
                    # work cannot run between active decode steps.
                    for slot,r,hand in admissions:
                        ts=now()
                        logits,cache=hand.decode_cache(self.d,graph.slot(slot) if graph else None)
                        stream.synchronize()
                        r.record["d_merge_ms"]=now()-ts
                        with self.cv:
                            r.held_bytes=0
                            r.chain_store=None  # The handoff and any D work have retired.
                        state=DecodeState(r,hand.n,hand.cap,hand.original_next_position)
                        if graph:
                            if self.emit(state,int(logits.argmax().item())):
                                running[slot]=state
                        else:
                            state.ids,state.times,reason=self.d.generate(
                                logits,cache,hand.n,hand.cap,bool(self.o["fixed"]),hand.original_next_position)
                            stream.synchronize()
                            self.finish(state,reason)
                        del logits,cache,hand
                    if running:
                        slots=list(running)
                        batch=len(slots)
                        self.max_decode_batch=max(self.max_decode_batch,batch)
                        self.decode_batches.append(batch)
                        logits=graph.step([running[s].ids[-1] for s in slots],
                                          [running[s].n+len(running[s].ids)-1 for s in slots],slots,
                                          [(running[s].first_position or running[s].n)+len(running[s].ids)-1
                                           for s in slots])
                        for slot,token in zip(slots,logits.argmax(1).tolist(),strict=True):
                            if not self.emit(running[slot],token):
                                del running[slot]
                    continue
                r,selected,resume,p_id,qlen=selection
                if self.o["variant"]=="sp_d":
                    self.draft_quantum(r,selected,p_id,qlen,stream)
                    continue
                ts=now()
                if selected:
                    if len(selected) in self.background_graphs and all(hi-lo==self.background_graphs[len(selected)].span for lo,hi in selected):
                        r.job=self.background_graphs[len(selected)].job(r.row["prompt"],selected,
                              origin="prefix" if self.o["variant"]=="exact" else "span")
                    elif self.o["variant"]=="exact":
                        r.job=SpanJob(self.d,r.row["prompt"],*selected[0])
                    elif self.o["variant"]=="chain":
                        if r.chain_store is None:
                            r.chain_store=self.d.allocate(min(self.o["prefix"],len(r.row["prompt"])-1))
                        r.job=CausalChunkJob(self.d,r.row["prompt"],*selected[0],r.chain_store,
                                             r.chain_low,self.o["chain_skip"])
                    else:
                        r.job=PackedSpanJob(self.d,r.row["prompt"],selected,thin=self.o["thin"],halo=self.o["halo"])
                before=snapshot(r.job.work)
                begin_layer=r.job.cursor
                completed=r.job.step(self.o["quantum_layers"])
                published=(r.job.pieces() if self.o["variant"]=="asym" else [r.job.result()]) if completed else []
                stream.synchronize()
                end=now()
                with self.cv:
                    accumulate(r.dwork,r.job.work,before)
                    r.record["quanta"].append(dict(start=ts,end=end,begin_layer=begin_layer,
                                                   end_layer=r.job.cursor,p_request=p_id,queue=qlen,
                                                   d_ready_at_end=len(self.ready)))
                    self.trace("bg_end",r,duration=end-ts,ready=len(self.ready),done=completed)
                    if end-ts>self.o["quantum_cap_ms"]:
                        self.o["background_enabled"]=False
                        self.trace("budget_trip",r,overrun_ms=end-ts-self.o["quantum_cap_ms"])
                    if completed or r.claimed or not self.o["background_enabled"]:
                        reserved=r.record.pop("active_reserved")
                        if not r.claimed and self.o["variant"]!="chain":
                            r.held_bytes-=reserved
                        if published and not r.claimed:
                            r.pieces.extend(published)
                            accumulate(r.complete_work,r.job.work,(0,0,0))
                            if self.o["variant"]!="chain":
                                r.held_bytes+=sum(p.bytes for p in published)
                            r.record["completed_spans"]+=len(published)
                            self.trace("publish",r,pieces=len(published))
                        r.job=None
                        self.d_current=None
                    self.d_issuing=None
                    self.cv.notify_all()

    def draft_quantum(self,r,new,p_id,qlen,stream):
        from .layer_draft import DraftJob
        begin=now()
        if new:
            r.job=DraftJob(self.layer_draft,r.row["prompt"],self.o["lookahead"],self.draft_store)
        setup=now()
        layer,phase=r.job.cursor,r.job.phase
        completed=r.job.step(1)
        result=r.job.result() if completed else None
        stream.synchronize()
        end=now()
        with self.cv:
            r.record["quanta"].append(dict(start=begin,end=end,begin_layer=layer,end_layer=r.job.cursor,
                                           phase="draft_"+phase,setup_ms=setup-begin,p_request=p_id,queue=qlen,
                                           d_ready_at_end=len(self.ready)))
            self.trace("bg_end",r,duration=end-begin,done=completed,ready=len(self.ready),work="draft")
            if end-begin>self.o["quantum_cap_ms"]:
                self.o["background_enabled"]=False
                self.trace("budget_trip",r,overrun_ms=end-begin-self.o["quantum_cap_ms"])
            if completed or r.claimed or not self.o["background_enabled"]:
                reserve=r.record.pop("active_reserved")
                if not r.claimed:
                    r.held_bytes-=reserve
                if completed and not r.claimed and self.o["background_enabled"]:
                    r.record.update(draft_completed=now(),draft_output_ids=r.job.look_ids)
                    r.draft_selection=self.selector.submit(self.compress_draft,r.row,result)
                    self.trace("publish_draft",r,scores=len(result))
                r.job=None
                self.d_current=None
            self.d_issuing=None
            self.cv.notify_all()

    def compress_draft(self,row,scores):
        from ..pd_tts_salience_workload_reduction.salience import choose
        result=choose(row,self.o["sp_keep"],"span",scores)
        pos=result["kept_original_positions"] if self.o["sp_position_original"] else None
        return result["prompt"],pos,now()

    def graph_worker_check(self):
        """Capture scratch is reusable only after bitwise comparison against the same eager geometry."""
        for count,engine in self.background_graphs.items():
            width=engine.span
            spans=[(i*width,(i+1)*width) for i in range(count)]
            if spans[-1][1]>len(self.sample):
                raise ValueError("Sample cannot warm the requested span graph.")
            eager=PackedSpanJob(self.d,self.sample,spans,thin=engine.thin)
            eager.step(len(self.d.layers))
            expected=eager.pieces()
            job=engine.job(self.sample,spans)
            while not job.step(engine.layers):
                pass
            actual=job.pieces()
            if not all(torch.equal(a.kv,b.kv) for a,b in zip(actual,expected,strict=True)):
                raise RuntimeError("Captured background state differs from the eager BF16 trace.")

    def run(self,rows,scale,calibration_prompt):
        self.sample=calibration_prompt
        self.decode_capacity=self.o["context_capacity"]
        with ThreadPoolExecutor(max_workers=1) as selector:
            self.selector=selector
            threads=[Thread(target=self.safe_thread,args=(target,)) for target in (self.prefill,self.d_loop)]
            for thread in threads:
                thread.start()
            with self.cv:
                self.cv.wait_for(lambda:self.stop or self.primed==2)
                self.origin=now()+50
                self.cv.notify_all()
            for row in rows:
                arrival=self.origin+row["at_s"]*scale*1000
                sleep(max(0,(arrival-now())/1000))
                with self.cv:
                    if self.stop:
                        break
                    r=Request(row,arrival,dict(id=row["id"],task=row["task"],arrival=arrival,release=now(),
                                               input_tokens=len(row["prompt"]),quanta=[],pauses=0,resumes=0,
                                               completed_spans=0))
                    if self.o["variant"] in ("asym","chain"):
                        r.estimate=selector.submit(self.select,r)
                    self.requests.append(r)
                    self.q.append(r)
                    self.trace("arrival",r,queue=len(self.q))
                    self.cv.notify_all()
            with self.cv:
                self.input_done=True
                self.cv.notify_all()
            for thread in threads:
                thread.join()
        if self.error:
            raise RuntimeError(self.error)
        if len(self.requests)!=len(rows) or any("d_end" not in r.record for r in self.requests):
            raise RuntimeError("An offered request did not drain.")
        for r in self.requests:
            if r.estimate and r.estimate.done():
                low,t,end=r.estimate.result()
                r.record.update(estimate_start=t,estimate_done=end)
                if self.o["variant"]=="asym":
                    r.record["planned_span_count"]=len(low)
            r.record["d_work"]=r.dwork.dict(self.d)
            r.record["used_d_work"]=r.used_work.dict(self.d)
        records=[r.record for r in self.requests]
        summary=self.summarize(records)
        return records,self.timeline,summary

    def summarize(self,records):
        ttft,tpot,tbt=[],[],[]
        decode_pass,joint_pass,out,good=0,0,0,0
        for r in records:
            times=r["token_ms"]
            n=len(times)
            f=(times[0]-r["arrival"]) if n else (r["d_end"]-r["arrival"])
            gaps=[y-x for x,y in zip(times,times[1:]) if y>x]
            p=(times[-1]-times[0])/(n-1) if n>1 else None
            ttft.append(f)
            tbt.extend(gaps)
            if p is not None:
                tpot.append(p)
            ok=bool(n) and (p is None or p<=33) and max(gaps,default=0)<=34
            slo=ok and f<=5000
            out+=n
            decode_pass+=ok
            joint_pass+=slo
            good+=n if slo else 0
            r.update(ttft_ms=f,tpot_ms=p,max_tbt_ms=max(gaps,default=0),decode_pass=ok,joint_pass=slo)
        duration=max(r["d_end"] for r in records)-self.origin
        intervals=sorted((x["t"],x["id"]) for x in self.timeline if x["event"]=="decode_start")
        by_id={r["id"]:r for r in records}
        decode_busy,right=0,self.origin
        for left,rid in intervals:
            end=by_id[rid]["d_end"]
            decode_busy+=max(0,end-max(left,right))
            right=max(right,end)
        jobs=[v for r in records for v in r["quanta"]]
        host_background=sum(v["end"]-v["start"] for v in jobs)
        host_p={r["id"]:(r["p_start"],r["p_end"]) for r in records}
        overlap=sum(max(0,min(v["end"],host_p[v["p_request"]][1])-max(v["start"],host_p[v["p_request"]][0]))
                    for v in jobs)
        denom=sum(r["native_work"]["estimated_flop"] for r in records)
        p_work=sum(r["p_work"]["estimated_flop"] for r in records)
        d_work=sum(r["d_work"]["estimated_flop"] for r in records)
        used=sum(r["used_d_work"]["estimated_flop"] for r in records)
        q=lambda vals: {f"p{k}":percentile(vals,k/100) for k in (50,95,99)}
        return dict(offered=len(records),duration_ms=duration,offered_qps=(len(records)-1)/
                    ((records[-1]["arrival"]-self.origin)/1000) if len(records)>1 else None,
                    ttft_ms=q(ttft),tpot_ms=q(tpot),tbt_ms={**q(tbt),"max":max(tbt,default=None)},
                    e2e_ms=q([r["d_end"]-r["arrival"] for r in records]),
                    queue_ms=q([r["p_start"]-r["arrival"] for r in records]),
                    decode_pass=decode_pass,joint_pass=joint_pass,raw_out_tok_s=1000*out/duration,
                    joint_out_tok_s=1000*good/duration,background_quanta=len(jobs),
                    d_host_no_decode_ms=duration-decode_busy,d_background_ms=host_background,
                    d_background_overlap_p_host_ms=overlap,max_background_reserved_bytes=self.max_bg_bytes,
                    requests_with_any_reuse=sum(r["reuse_rows"]>0 for r in records),
                    requests_with_all_spans_ready=sum((n:=r.get("planned_span_count",0) or 0)>0 and
                                                     r["state_at_claim"]["completed"]==n for r in records),
                    estimator_done_before_claim=sum(r.get("estimate_done",float("inf"))<=r["p_start"] for r in records),
                    pauses=sum(r["pauses"] for r in records),resumes=sum(r["resumes"] for r in records),
                    d_handoffs_ready_during_background=sum(v["d_ready_at_end"]>0 for v in jobs),
                    guard_trips=sum(x["event"]=="budget_trip" for x in self.timeline),
                    fallbacks=sum(r["fallback"] for r in records),p_work_reduction=1-p_work/denom,
                    total_target_work_reduction=1-(p_work+d_work)/denom,
                    unused_background_flop=d_work-used,background_flop=d_work,
                    d_draft_reused=sum(r.get("draft_used",False) for r in records),
                    d_draft_fallback=sum(r.get("draft_fallback",False) for r in records),
                    d_draft_wasted_ms=sum(sum(v["end"]-v["start"] for v in r["quanta"]) for r in records
                                          if self.o["variant"]=="sp_d" and not r.get("draft_used")),
                    reserved_draft_kv_bytes=self.draft_store.numel()*self.draft_store.element_size()
                                            if self.draft_store is not None else 0,
                    decode_steps_by_batch={j:self.decode_batches.count(j) for j in sorted(set(self.decode_batches))},
                    max_decode_batch=self.max_decode_batch if self.o["decode_slots"] else 1)
