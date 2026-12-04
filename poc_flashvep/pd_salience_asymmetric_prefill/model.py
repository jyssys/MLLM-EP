"""Qwen3 dense BF16 forward with real packed prefill and paged causal continuation."""
from dataclasses import dataclass
import itertools
from pathlib import Path
from time import monotonic_ns

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.vllm_flash_attn import flash_attn_varlen_func

PAGE = 128


def sync(device):
    torch.cuda.synchronize(device)


def now():
    return monotonic_ns() / 1e6


def ceil_page(n):
    return ((n + PAGE - 1) // PAGE) * PAGE


def int_gpu(values, device):
    return torch.tensor(values, dtype=torch.int32, device=device)


def idx_gpu(values, device):
    return torch.tensor(values, dtype=torch.long, device=device)


def intervals(indices):
    """Return half-open contiguous runs in strictly increasing position order."""
    if not indices:
        raise ValueError("No query rows.")
    if indices != sorted(set(indices)) or indices[0] < 0:
        raise ValueError("Query rows must be unique and increasing.")
    return [(group[0], group[-1]+1) for _, g in itertools.groupby(
        enumerate(indices), lambda p: p[1]-p[0]) if (group := [x[1] for x in g])]


@dataclass
class AttnPlan:
    cu: torch.Tensor
    qmax: int
    kmax: int
    lengths_k: torch.Tensor | None = None
    table: torch.Tensor | None = None
    splits: int = 0

    @classmethod
    def packed(cls, lengths, device):
        if not lengths or min(lengths) < 1:
            raise ValueError("Packed attention requires nonempty sequences.")
        return cls(int_gpu([0, *itertools.accumulate(lengths)], device), max(lengths), max(lengths))

    @classmethod
    def causal_rows(cls, rows, capacity, device):
        runs = intervals(rows)
        ends = [e for _, e in runs]
        if ends[-1] > capacity or capacity % PAGE:
            raise ValueError("Query positions exceed paged cache.")
        widths = [e-s for s, e in runs]
        # Query run [s,e) against shared prefix [0,e). Bottom-right align gives
        # row j the causal boundary s+j. No duplication of paged K or V.
        table = torch.arange(ceil_page(max(ends))//PAGE, dtype=torch.int32, device=device)
        table = table.repeat(len(runs), 1)
        return cls(int_gpu([0, *itertools.accumulate(widths)], device), max(widths), max(ends),
                   int_gpu(ends, device), table)

    def apply(self, q, k, v):
        if self.table is None:
            return flash_attn_varlen_func(q, k, v, self.qmax, self.cu, self.kmax,
                                          cu_seqlens_k=self.cu, causal=True, fa_version=3)
        return flash_attn_varlen_func(
            q, k.view(-1, PAGE, *k.shape[1:]), v.view(-1, PAGE, *v.shape[1:]),
            self.qmax, self.cu, self.kmax, seqused_k=self.lengths_k,
            block_table=self.table, causal=True, fa_version=3, num_splits=self.splits)


class Dense:
    def __init__(self, path, device):
        self.device = torch.device(device)
        self.revision = Path(path).name
        self.lm = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            trust_remote_code=False).to(device).eval()
        c = self.lm.config
        if c.model_type != "qwen3" or getattr(c, "use_sliding_window", False):
            raise ValueError("Dense full-attention Qwen3 only.")
        self.layers = self.lm.model.layers
        self.hq, self.hk, self.dh = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.hidden, self.intermediate = c.hidden_size, c.intermediate_size
        self.max_context = c.max_position_embeddings
        self.width_weights = {}
        g = self.lm.generation_config.eos_token_id
        self.eos = set(g if isinstance(g, list) else [g])

    def inputs(self, prompt, positions):
        tokens = idx_gpu(prompt, self.device)
        pos = idx_gpu(positions, self.device)
        emb, rope = self.tensor_inputs(tokens, pos)
        return emb, rope, pos

    def tensor_inputs(self, tokens, pos):
        emb = self.lm.model.embed_tokens(tokens)
        cos, sin = self.lm.model.rotary_emb(emb[None], pos[None])
        return emb, (cos[0, :, None, :], sin[0, :, None, :])

    def allocate(self, capacity):
        return torch.empty((len(self.layers), 2, ceil_page(capacity), self.hk, self.dh),
                           dtype=torch.bfloat16, device=self.device)

    def qkv(self, layer, x, rope):
        b = layer.input_layernorm(x)
        a = layer.self_attn
        q = a.q_norm(a.q_proj(b).view(-1, self.hq, self.dh))
        k = a.k_norm(a.k_proj(b).view(-1, self.hk, self.dh))
        v = a.v_proj(b).view(-1, self.hk, self.dh)
        cs, ss = rope

        def rot(z):
            h, t = z.chunk(2, dim=-1)
            return z * cs + torch.cat((-t, h), dim=-1) * ss

        return rot(q), rot(k), v

    def narrow(self, index, width):
        layer = self.layers[index].mlp
        key = (index, width)
        if key not in self.width_weights:
            # A fixed, unlabeled weight-only ranking. No full FFN is evaluated
            # for the narrow rows at inference time.
            gate, up, down = layer.gate_proj.weight, layer.up_proj.weight, layer.down_proj.weight
            rank = torch.linalg.vector_norm(gate, dim=1, dtype=torch.float32)
            rank *= torch.linalg.vector_norm(up, dim=1, dtype=torch.float32)
            rank *= torch.linalg.vector_norm(down, dim=0, dtype=torch.float32)
            chosen = rank.topk(width).indices.sort().values
            self.width_weights[key] = (gate.index_select(0, chosen), up.index_select(0, chosen),
                                       down.index_select(1, chosen))
        return self.width_weights[key]

    def prime_width(self, layers, width):
        for index in layers:
            self.narrow(index, width)
        sync(self.device)

    def ff(self, index, layer, x, keep=None, width=None, low=None, exact_peer=None):
        if keep is None:
            return x + layer.mlp(layer.post_attention_layernorm(x))
        if exact_peer is not None:
            # Send only independent FFN input rows. Queue P's FFN before
            # the return copy joins both branches on P.
            both = layer.post_attention_layernorm(x)
            remote_x = both.index_select(0, low).to(exact_peer.device, non_blocking=True)
            with torch.cuda.device(exact_peer.device):
                remote_y = exact_peer.layers[index].mlp(remote_x)
            ret = torch.empty_like(x)
            ret.index_copy_(0, keep, layer.mlp(both.index_select(0, keep)))
            ret.index_copy_(0, low, remote_y.to(self.device, non_blocking=True))
            return x + ret
        out = x.clone()
        if keep.numel():
            p = x.index_select(0, keep)
            out.index_copy_(0, keep, p + layer.mlp(layer.post_attention_layernorm(p)))
        if width and low.numel():
            low_x = x.index_select(0, low)
            a = layer.post_attention_layernorm(low_x)
            gate, up, down = self.narrow(index, width)
            approx = F.linear(layer.mlp.act_fn(F.linear(a, gate)) * F.linear(a, up), down)
            out.index_copy_(0, low, low_x + approx)
        return out

    def layer(self, index, x, rope, plan, layer_cache=None, rows=None, keep=None, low=None,
              width=None, exact_peer=None):
        layer = self.layers[index]
        q, k, v = self.qkv(layer, x, rope)
        if layer_cache is not None:
            layer_cache[0].index_copy_(0, rows, k)
            layer_cache[1].index_copy_(0, rows, v)
        if plan.table is not None:
            if layer_cache is None:
                raise ValueError("Paged attention needs the integrated cache for this layer.")
            actual_k, actual_v = layer_cache[0], layer_cache[1]
        else:
            actual_k, actual_v = k, v
        a = plan.apply(q, actual_k, actual_v).reshape(x.shape[0], -1)
        x = x + layer.self_attn.o_proj(a)
        return self.ff(index, layer, x, keep, width, low, exact_peer), k, v

    def logits(self, x):
        return self.lm.lm_head(self.lm.model.norm(x[-1:]))[0].float()

    def batched_logits(self, x):
        return self.lm.lm_head(self.lm.model.norm(x)).float()

    def prefill(self, prompt, cap, *, positions=None, skip=None, low_rows=None, width=None,
                peer=None, capture=None):
        n = len(prompt)
        if positions is None:
            positions = list(range(n))
        if not n or n+cap > self.max_context or len(positions) != n or positions[-1] >= self.max_context:
            raise ValueError("Invalid input geometry for pinned Qwen3 context limit.")
        x, rope, _ = self.inputs(prompt, positions)
        indices = torch.arange(n, device=self.device, dtype=torch.long)
        plan = AttnPlan.packed([n], self.device)
        cache = self.allocate(n+cap)
        low, keep = None, None
        if low_rows is not None:
            low_set = set(low_rows)
            low = idx_gpu(low_rows, self.device)
            keep = idx_gpu([j for j in range(n) if j not in low_set], self.device)
        for i in range(len(self.layers)):
            partition = peer is not None or (skip is not None and i in skip)
            x, k, v = self.layer(i, x, rope, plan, cache[i], indices,
                                 keep=keep if partition else None, low=low if partition else None,
                                 width=width if partition else None, exact_peer=peer)
            if capture:
                capture(i, x, k, v)
        return self.logits(x), cache

    def decode_step(self, token, length, cache, *, position=None):
        ids, rope, rows = self.inputs([token], [length if position is None else position])
        if position is not None and position != length:
            rows = idx_gpu([length], self.device)
        plan = AttnPlan.causal_rows([length], cache.shape[2], self.device)
        for i in range(len(self.layers)):
            ids, _, _ = self.layer(i, ids, rope, plan, cache[i], rows)
        return self.logits(ids)

    def generate(self, logits, cache, length, cap, fixed=False, first_position=None):
        ids, times = [], []
        for j in range(cap):
            token = int(logits.argmax().item())
            if not fixed and token in self.eos:
                return ids, times, "stop"
            ids.append(token)
            times.append(now())
            if j+1 < cap:
                position = first_position+j if first_position is not None else None
                logits = self.decode_step(token, length+j, cache, position=position)
        return ids, times, "fixed" if fixed else "length"
