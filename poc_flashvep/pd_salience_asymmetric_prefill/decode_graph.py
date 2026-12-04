"""Fixed-address batched decode. Sequence lengths and physical slot IDs stay dynamic."""
from dataclasses import dataclass

import torch

from .model import AttnPlan, PAGE, ceil_page


@dataclass
class StepGraph:
    graph: torch.cuda.CUDAGraph
    feed_cpu: torch.Tensor
    feed: torch.Tensor
    cu: torch.Tensor
    logits: torch.Tensor


class GraphDecode:
    def __init__(self, model, capacity, slots, *, num_splits=0):
        if slots<1 or not 1<=capacity<=model.max_context:
            raise ValueError("Invalid graph cache limits.")
        self.m, self.capacity, self.slots = model, ceil_page(capacity), slots
        self.cache = model.allocate(slots*self.capacity)
        self.splits=num_splits
        self.pages = torch.arange(self.capacity//PAGE,device=self.m.device,dtype=torch.int32)
        self.graphs = {}

    def slot(self, slot):
        if not 0<=slot<self.slots:
            raise ValueError("Invalid decode slot.")
        return self.cache[:,:,slot*self.capacity:(slot+1)*self.capacity]

    def forward(self, feed, cu):
        m = self.m
        tokens, pos, physical, rope_pos = feed
        x, rope = m.tensor_inputs(tokens,rope_pos)
        indices = physical*self.capacity+pos
        table = physical.to(torch.int32)[:,None]*(self.capacity//PAGE)+self.pages[None,:]
        plan=AttnPlan(cu,1,self.capacity,(pos+1).to(torch.int32),table,self.splits)
        for i in range(len(m.layers)):
            x, _, _ = m.layer(i,x,rope,plan,self.cache[i],indices)
        return m.batched_logits(x)

    def prepare(self):
        device=self.m.device
        self.cache.zero_()
        torch.cuda.current_stream(device).synchronize()
        for n in range(1,self.slots+1):
            cpu=torch.zeros((4,n),dtype=torch.long,pin_memory=True)
            cpu[2]=torch.arange(n)
            feed=cpu.to(device,non_blocking=True)
            cu=torch.arange(n+1,device=device,dtype=torch.int32)
            self.forward(feed,cu)
            torch.cuda.current_stream(device).synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream(device)):
                logits=self.forward(feed,cu)
            # A captured kernel holds addresses, not Python references. Keep the
            # externally allocated query offsets alive across all replays.
            self.graphs[n]=StepGraph(graph,cpu,feed,cu,logits)

    def step(self, tokens, positions, slots, rope_positions=None):
        n=len(tokens)
        if n not in self.graphs or len(positions)!=n or len(slots)!=n or len(set(slots))!=n:
            raise ValueError("Wrong batched decode geometry.")
        if not all(0<=j<self.slots for j in slots) or not all(0<=p<self.capacity for p in positions):
            raise ValueError("Decode exceeds a slot.")
        rope_positions=positions if rope_positions is None else rope_positions
        if len(rope_positions)!=n or not all(0<=p<self.m.max_context for p in rope_positions):
            raise ValueError("Decode exceeds rotary position capacity.")
        capture=self.graphs[n]
        for i,values in enumerate((tokens,positions,slots,rope_positions)):
            # The prior step has retired before reusing this pinned staging area.
            for j,value in enumerate(values):
                capture.feed_cpu[i,j]=value
        capture.feed.copy_(capture.feed_cpu,non_blocking=True)
        capture.graph.replay()
        return capture.logits
