"""Replay short independent-span layer groups without per-layer host submission."""
import torch

from .cooperative import Piece, Work, triangular
from .model import AttnPlan


class SpanGraph:
    """One D worker owns the scratch. Published states never alias this storage."""
    def __init__(self,m,span,count,layers,thin):
        self.m,self.span,self.count,self.layers,self.thin=m,span,count,layers,thin
        self.rows=span*count
        self.plan=AttnPlan.packed([span]*count,m.device)
        self.x,self.rope,_=m.inputs([0]*self.rows,list(range(span))*count)
        self.cache=m.allocate(self.rows)
        self.empty=torch.empty(0,device=m.device,dtype=torch.long)
        self.feed=torch.empty((2,self.rows),device=m.device,dtype=torch.long)
        self.feed_cpu=torch.empty((2,self.rows),dtype=torch.long,pin_memory=True)
        self.graphs={}
        self.pool=torch.cuda.graph_pool_handle()

    def forward(self,begin,end):
        m=self.m
        for i in range(begin,end):
            skip=bool(self.thin and (i+1)%self.thin==0)
            updated,k,v=m.layer(i,self.x,self.rope,self.plan,
                                 keep=self.empty if skip else None,low=self.empty if skip else None)
            self.x.copy_(updated)
            self.cache[i,0,:self.rows].copy_(k)
            self.cache[i,1,:self.rows].copy_(v)

    def prepare(self):
        stream=torch.cuda.current_stream(self.m.device)
        for lo in range(0,len(self.m.layers),self.layers):
            hi=min(len(self.m.layers),lo+self.layers)
            self.forward(lo,hi)
            stream.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream,pool=self.pool):
                self.forward(lo,hi)
            self.graphs[lo]=hi,graph

    def job(self,prompt,spans,origin="span"):
        if len(spans)!=self.count or any(hi-lo!=self.span for lo,hi in spans):
            raise ValueError("Captured span shape does not match this job.")
        positions=[j for lo,hi in spans for j in range(lo,hi)]
        # Two stream-local copies; the reusable staging buffers retire at quantum end.
        self.feed_cpu[0].copy_(torch.tensor([prompt[i] for i in positions],dtype=torch.long))
        self.feed_cpu[1].copy_(torch.tensor(positions,dtype=torch.long))
        self.feed.copy_(self.feed_cpu,non_blocking=True)
        x,rope=self.m.tensor_inputs(*self.feed)
        self.x.copy_(x)
        self.rope[0].copy_(rope[0])
        self.rope[1].copy_(rope[1])
        return SpanGraphJob(self,spans,origin)


class SpanGraphJob:
    def __init__(self,engine,spans,origin):
        self.engine,self.spans,self.origin=engine,spans,origin
        self.cursor,self.work=0,Work()

    def step(self,count):
        e=self.engine
        if count!=e.layers:
            raise ValueError("Graph cannot change a captured quantum.")
        end,graph=e.graphs[self.cursor]
        graph.replay()
        steps=end-self.cursor
        full=sum(not e.thin or (i+1)%e.thin!=0 for i in range(self.cursor,end))
        self.work.add(steps*e.rows,steps*e.count*triangular(e.span),full*e.rows*e.m.intermediate)
        self.cursor=end
        return self.cursor==len(e.m.layers)

    def pieces(self):
        e=self.engine
        if self.cursor!=len(e.m.layers):
            raise ValueError("Cannot publish partially retired graph state.")
        return [Piece(lo,hi,e.cache[:,:,i*e.span:(i+1)*e.span].clone(memory_format=torch.contiguous_format),
                      self.origin) for i,(lo,hi) in enumerate(self.spans)]

    def result(self):
        return self.pieces()[0]
