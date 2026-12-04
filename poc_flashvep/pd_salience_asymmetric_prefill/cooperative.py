"""Independent Span prefill, resume, causal recovery, and D-local KV merge."""
from dataclasses import dataclass
import math

import torch

from .model import AttnPlan, idx_gpu


@dataclass
class Work:
    projection_rows: int = 0
    ffn_neuron_rows: int = 0
    pairs: int = 0

    def add(self, rows, pairs, neurons):
        self.projection_rows += rows
        self.ffn_neuron_rows += neurons
        self.pairs += pairs

    def dict(self, model):
        # Implemented dense linear operations and requested causal products.
        # Norm, RoPE, softmax, launch and tile padding are not FLOP-counted.
        h, d = model.hidden, model.dh
        p = 2*h*d*(2*model.hq+2*model.hk)*self.projection_rows
        f = 6*h*self.ffn_neuron_rows
        a = 4*model.hq*d*self.pairs
        return dict(projection_token_layers=self.projection_rows, ffn_neuron_rows=self.ffn_neuron_rows,
                    attention_pairs=self.pairs, projection_flop=p, ffn_flop=f,
                    attention_flop=a, estimated_flop=p+f+a)


def triangular(n):
    return n*(n+1)//2


def reference_work(model, n):
    depth = len(model.layers)
    return Work(depth*n, depth*n*model.intermediate, depth*triangular(n))


@dataclass
class Piece:
    lo: int
    hi: int
    kv: torch.Tensor
    origin: str

    @property
    def bytes(self):
        return self.kv.numel()*self.kv.element_size()


class SpanJob:
    """Allocate a per-span store. Publish only after the final layer retires."""
    def __init__(self, model, prompt, lo, hi, halo=0, thin=0, anchor=0, late_skip=0):
        if not 0 <= lo < hi <= len(prompt) or min(halo, thin, anchor) < 0:
            raise ValueError("Invalid closed span contract.")
        self.model, self.lo, self.hi, self.thin, self.late_skip = model, lo, hi, thin, late_skip
        left = max(0, lo-halo)
        early = list(range(min(anchor, left)))
        positions = early + list(range(left, hi))
        self.context = len(positions)-hi+lo
        self.rows = len(positions)
        self.x, self.rope, _ = model.inputs([prompt[x] for x in positions], positions)
        self.plan = AttnPlan.packed([self.rows], model.device)
        self.cursor = 0
        self.work = Work()
        self.kv = torch.empty((len(model.layers), 2, hi-lo, model.hk, model.dh),
                              dtype=torch.bfloat16, device=model.device)
        self.low = idx_gpu([], model.device)
        self.all_rows = idx_gpu(list(range(self.rows)), model.device)
        self.kind = "prefix" if lo==0 and not thin and not late_skip else "span"

    def step(self, count):
        if count < 1:
            raise ValueError("Background quantum must contain at least one layer.")
        m = self.model
        end = min(len(m.layers), self.cursor+count)
        for i in range(self.cursor, end):
            skip = bool(self.thin and (i+1) % self.thin == 0) or i >= len(m.layers)-self.late_skip
            self.x, k, v = m.layer(i, self.x, self.rope, self.plan,
                                   keep=self.low if skip else None, low=self.all_rows if skip else None)
            self.kv[i, 0].copy_(k[self.context:])
            self.kv[i, 1].copy_(v[self.context:])
            self.work.add(self.rows, triangular(self.rows), 0 if skip else self.rows*m.intermediate)
        self.cursor = end
        return self.cursor == len(m.layers)

    def result(self):
        if self.cursor != len(self.model.layers):
            raise ValueError("Cannot publish a partial-layer span.")
        return Piece(self.lo, self.hi, self.kv, self.kind)


class PackedSpanJob:
    """A bounded, resumable layer group over several independent short spans."""
    def __init__(self, model, prompt, spans, thin=0, halo=0):
        self.model, self.spans, self.thin = model, spans, thin
        positions, gather, lengths = [], [], []
        for lo, hi in spans:
            if not 0 <= lo < hi <= len(prompt):
                raise ValueError("Span outside prompt.")
            left = max(0,lo-halo)
            gather.extend(range(len(positions)+lo-left,len(positions)+hi-left))
            positions.extend(range(left,hi))
            lengths.append(hi-left)
        self.plan = AttnPlan.packed(lengths, model.device)
        self.x, self.rope, _ = model.inputs([prompt[i] for i in positions],positions)
        self.gather = idx_gpu(gather,model.device)
        self.empty = idx_gpu([],model.device)
        self.kv = torch.empty((len(model.layers),2,len(gather),model.hk,model.dh),
                              device=model.device,dtype=torch.bfloat16)
        self.rows = len(positions)
        self.pairs = sum(triangular(n) for n in lengths)
        self.cursor = 0
        self.work = Work()

    def step(self,count):
        model = self.model
        end = min(len(model.layers),self.cursor+count)
        for i in range(self.cursor,end):
            skip = bool(self.thin and (i+1)%self.thin==0)
            self.x,k,v = model.layer(i,self.x,self.rope,self.plan,
                                     keep=self.empty if skip else None,low=self.empty if skip else None)
            self.kv[i,0].copy_(k.index_select(0,self.gather))
            self.kv[i,1].copy_(v.index_select(0,self.gather))
            self.work.add(self.rows,self.pairs,0 if skip else self.rows*model.intermediate)
        self.cursor = end
        return end==len(model.layers)

    def pieces(self):
        if self.cursor!=len(self.model.layers):
            raise ValueError("Cannot publish a partially computed group.")
        result=[]
        left=0
        for lo,hi in self.spans:
            right=left+hi-lo
            # Independent contiguous buffers. A later P copy needs no D gather.
            result.append(Piece(lo,hi,self.kv[:,:,left:right].contiguous(),"span"))
            left=right
        return result


class CausalChunkJob:
    """Append a complete causal chunk over a D-local prefix already produced in FIFO order."""
    def __init__(self, model, prompt, lo, hi, store, low_rows, late_skip):
        if not 0<=lo<hi<=min(len(prompt),store.shape[2]):
            raise ValueError("Invalid causal chunk.")
        self.model,self.lo,self.hi,self.store=model,lo,hi,store
        self.cursor,self.work,self.late_skip=0,Work(),late_skip
        self.width=hi-lo
        rows=list(range(lo,hi))
        self.x,self.rope,self.indices=model.inputs(prompt[lo:hi],rows)
        self.plan=AttnPlan.causal_rows(rows,store.shape[2],model.device)
        low=[i for i in range(self.width) if lo+i in low_rows]
        high=[i for i in range(self.width) if lo+i not in low_rows]
        self.low=idx_gpu(low,model.device)
        self.high=idx_gpu(high,model.device)
        self.attn_pairs=sum(i+1 for i in rows)

    def step(self,count):
        m=self.model
        end=min(len(m.layers),self.cursor+count)
        for i in range(self.cursor,end):
            skip=self.low.numel()>0 and i>=len(m.layers)-self.late_skip
            self.x,_,_=m.layer(i,self.x,self.rope,self.plan,self.store[i],self.indices,
                               keep=self.high if skip else None,low=self.low if skip else None)
            self.work.add(self.width,self.attn_pairs,
                          (self.high.numel() if skip else self.width)*m.intermediate)
        self.cursor=end
        return end==len(m.layers)

    def result(self):
        if self.cursor!=len(self.model.layers):
            raise ValueError("Cannot publish a partial causal chunk.")
        return Piece(self.lo,self.hi,self.store[:,:,self.lo:self.hi],
                     "causal_prefix_sparse_ffn" if self.late_skip else "prefix")


def batch_spans(model, prompt, spans, *, halo=0, thin=0, anchor=0, late_skip=0):
    """Actual FA3 varlen execution. Halos/anchors count as repeated rows."""
    if not spans:
        return [], Work()
    pos, lengths, src = [], [], []
    for lo, hi in spans:
        if not 0 <= lo < hi <= len(prompt):
            raise ValueError("Span outside the prompt.")
        left = max(0, lo-halo)
        positions = list(range(min(anchor, left))) + list(range(left, hi))
        n = len(positions)
        src.extend(range(len(pos)+n-(hi-lo), len(pos)+n))
        lengths.append(n)
        pos.extend(positions)
    x, rope, _ = model.inputs([prompt[j] for j in pos], pos)
    plan = AttnPlan.packed(lengths, model.device)
    gather = idx_gpu(src, model.device)
    saved = torch.empty((len(model.layers), 2, len(src), model.hk, model.dh),
                        dtype=torch.bfloat16, device=model.device)
    empty = idx_gpu([], model.device)
    rows = len(pos)
    work = Work()
    pairs = sum(triangular(x) for x in lengths)
    for i in range(len(model.layers)):
        drop = bool(thin and (i+1) % thin == 0) or i >= len(model.layers)-late_skip
        x, k, v = model.layer(i, x, rope, plan, keep=empty if drop else None, low=empty if drop else None)
        saved[i, 0].copy_(k.index_select(0, gather))
        saved[i, 1].copy_(v.index_select(0, gather))
        work.add(rows, pairs, 0 if drop else rows*model.intermediate)
    result = []
    start = 0
    for lo, hi in spans:
        end = start+hi-lo
        result.append(Piece(lo, hi, saved[:, :, start:end], "span"))
        start = end
    return result, work


def recovered_rows(pieces, n, ratio=0, rule="edge"):
    if not 0 <= ratio <= 1:
        raise ValueError("Recovery ratio out of range.")
    cache_rows = set()
    priorities = []
    for piece in pieces:
        if not 0 <= piece.lo < piece.hi <= n:
            raise ValueError("Invalid KV piece geometry.")
        values = set(range(piece.lo,piece.hi))
        if cache_rows & values:
            raise ValueError("Multiple owners for a KV row.")
        cache_rows |= values
        for j in values:
            if rule == "edge":
                priority = min(j-piece.lo, piece.hi-1-j)
            elif rule == "first":
                priority = j-piece.lo
            elif rule == "spaced":
                priority = (j*2654435761) & 0xffffffff
            else:
                raise ValueError("Unknown recovery rule")
            priorities.append((priority, j))
    repair = set(j for _, j in sorted(priorities)[:math.ceil(ratio*len(cache_rows))])
    # The first output uses the last prompt row's recalculated hidden state.
    redo = (set(range(n))-cache_rows) | repair | {n-1}
    return sorted(redo), sorted(redo & cache_rows)


@dataclass
class Handoff:
    logits: torch.Tensor
    packed: torch.Tensor
    rows: list
    pieces: list[Piece]
    n: int
    cap: int
    work: Work
    d_to_p_bytes: int
    recovered: int
    sequence_capacity: int
    used_base_rows: int
    original_next_position: int | None = None

    def decode_cache(self, decoder, out=None):
        """Reconstruct D's cache from D-local spans plus P-owned changed rows."""
        if out is None:
            out = decoder.allocate(self.n+self.cap)
        if out.shape[2]<self.n+self.cap or out.device!=decoder.device:
            raise ValueError("Destination KV cannot hold the request.")
        for piece in self.pieces:
            if piece.kv.device != decoder.device:
                raise ValueError("Expected the original D-local state owner.")
            out[:, :, piece.lo:piece.hi].copy_(piece.kv)
        index = idx_gpu(self.rows, decoder.device)
        out.index_copy_(2, index, self.packed.to(decoder.device, non_blocking=True))
        first = self.logits.to(decoder.device, non_blocking=True)
        return first, out

    @property
    def p_to_d_bytes(self):
        return self.packed.numel()*self.packed.element_size()+self.logits.numel()*self.logits.element_size()


def integrate(model, prompt, cap, pieces, recovery=0, rule="edge", capture=None,
              low_rows=(), late_skip=0):
    n = len(prompt)
    rows, repaired = recovered_rows(pieces, n, recovery, rule)
    x, rope, indices = model.inputs([prompt[i] for i in rows], rows)
    kv = model.allocate(n+cap)
    # A 100% recovery makes no read from discarded D state.
    redo = set(rows)
    reused = []
    incoming = 0
    for p in pieces:
        if all(j in redo for j in range(p.lo, p.hi)):
            continue
        kv[:, :, p.lo:p.hi].copy_(p.kv.to(model.device, non_blocking=True))
        incoming += p.bytes if p.kv.device != model.device else 0
        reused.append(p)
    plan = (AttnPlan.packed([n], model.device) if len(rows)==n
            else AttnPlan.causal_rows(rows, kv.shape[2], model.device))
    low_set=set(low_rows) if late_skip else set()
    low,high=None,None
    if low_set:
        low=idx_gpu([j for j,r in enumerate(rows) if r in low_set],model.device)
        high=idx_gpu([j for j,r in enumerate(rows) if r not in low_set],model.device)
    for i in range(len(model.layers)):
        reduce=bool(low_set) and i>=len(model.layers)-late_skip
        x, k, v = model.layer(i,x,rope,plan,kv[i],indices,keep=high if reduce else None,
                              low=low if reduce else None)
        if capture:
            capture(i, x, kv[i, 0, :n], kv[i, 1, :n])
    omitted=low.numel()*late_skip if low is not None else 0
    work = Work(len(rows)*len(model.layers),(len(rows)*len(model.layers)-omitted)*model.intermediate,
                len(model.layers)*sum(j+1 for j in rows))
    compact = kv.index_select(2, indices)
    return Handoff(model.logits(x), compact, rows, reused, n, cap, work, incoming,
                   len(repaired), kv.shape[2], n-len(rows))


def full_handoff(model, prompt, cap, **kwargs):
    logits, kv = model.prefill(prompt, cap, **kwargs)
    n = len(prompt)
    return Handoff(logits, kv[:, :, :n].contiguous(), list(range(n)), [], n, cap,
                   reference_work(model, n), 0, 0, kv.shape[2], 0)
