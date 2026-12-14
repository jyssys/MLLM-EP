"""Isolated BF16 replay of DFlash context representations on two H100s."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from torch.nn.functional import linear
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope

from ..sd_pdv_motivation_discovery.config import DRAFTS, snapshot
from ..sd_pdv_phase7.common import digest, write


def weights():
    model = snapshot(DRAFTS['dflash'])
    config = json.loads((model / 'config.json').read_text())
    c = config
    with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as f:
        kv = torch.cat([f.get_tensor(f'layers.{i}.self_attn.{part}_proj.weight')
                        for i in range(c['num_hidden_layers']) for part in ('k','v')])
        kn = torch.stack([f.get_tensor(f'layers.{i}.self_attn.k_norm.weight')
                          for i in range(c['num_hidden_layers'])])
        fc = f.get_tensor('fc.weight')
        hn = f.get_tensor('hidden_norm.weight')
    with set_current_vllm_config(VllmConfig()):
        rope = get_rope(c['head_dim'],c['max_position_embeddings'],dtype=torch.bfloat16,
                        rope_parameters={'rope_theta':c['rope_theta']}).cos_sin_cache
    return model, c, (kv, kn, fc, hn, rope)


def project(x, weights, pos, c):
    kv, kn, _, hn, rope = weights
    n = x.shape[0]
    l, h, d = (c[name] for name in ('num_hidden_layers','num_key_value_heads','head_dim'))
    normal = torch.empty_like(x)
    ops.rms_norm(normal, x, hn, c['rms_norm_eps'])
    out = linear(normal, kv).view(n, l, 2, h, d).permute(2, 1, 0, 3, 4).contiguous()
    k = torch.empty_like(out[0])
    ops.rms_norm(k, out[0], kn, c['rms_norm_eps'])
    ops.rotary_embedding(pos.repeat(l), k.view(l*n,h*d), None, d, rope, True)
    out[0].copy_(k)
    return out


def time_case(fn, gpu_ids):
    for i in gpu_ids:
        torch.cuda.synchronize(i)
    before = perf_counter()
    out = fn()
    for i in gpu_ids:
        torch.cuda.synchronize(i)
    return (perf_counter() - before) * 1000, out


@torch.inference_mode()
def replay(tokens, repeat):
    if torch.cuda.device_count()!=2 or not torch.cuda.can_device_access_peer(0,1):
        raise ValueError('The representation experiment requires two visible peer GPUs.')
    path, cfg, cpu = weights()
    gpu = [tuple(x.to(f'cuda:{i}') for x in cpu) for i in (0,1)]
    rows = []
    for n in tokens:
        pos = [torch.arange(n, device=f'cuda:{i}') for i in (0,1)]
        generator = torch.Generator(device='cuda:0').manual_seed(130031 + n)
        raw = torch.randn(n, cpu[2].shape[1], device='cuda:0', dtype=torch.bfloat16, generator=generator)
        ranges = [slice(i,min(n,i+8192)) for i in range(0,n,8192)]
        compressed = torch.cat([linear(raw[s],gpu[0][2]) for s in ranges])
        wire_kv = [project(compressed[s],gpu[0],pos[0][s],cfg) for s in ranges]
        remote_kv = [torch.empty_like(x, device='cuda:1') for x in wire_kv]
        remote_raw = torch.empty_like(raw, device='cuda:1')
        remote_fused = torch.empty_like(compressed, device='cuda:1')

        def ready_kv():
            for a,b in zip(wire_kv,remote_kv,strict=True):
                b.copy_(a, non_blocking=True)
            return remote_kv

        def fused():
            remote_fused.copy_(compressed, non_blocking=True)
            return [project(remote_fused[s],gpu[1],pos[1][s],cfg) for s in ranges]

        def full():
            remote_raw.copy_(raw, non_blocking=True)
            return [project(linear(remote_raw[s],gpu[1][2]),gpu[1],pos[1][s],cfg) for s in ranges]

        def producer_work():
            return [project(compressed[s],gpu[0],pos[0][s],cfg) for s in ranges]

        cases = dict(ready_kv_copy=ready_kv, fused_copy_plus_rebuild=fused,
                     raw_copy_plus_rebuild=full, producer_context_project=producer_work)
        counts = dict(ready_kv_copy=sum(t.nbytes for t in wire_kv),
                      fused_copy_plus_rebuild=compressed.nbytes, raw_copy_plus_rebuild=raw.nbytes,
                      producer_context_project=0)
        gold = ready_kv()
        for _ in range(3):
            for case in cases.values():
                time_case(case, (0,1))
        exact = {}
        for name in ('ready_kv_copy','fused_copy_plus_rebuild','raw_copy_plus_rebuild'):
            _, out = time_case(cases[name],(0,1))
            exact[name] = all(torch.equal(a.view(torch.int16),b.view(torch.int16))
                              for a,b in zip(gold,out,strict=True))
        for i in range(repeat):
            order = list(cases) if i % 2 == 0 else list(reversed(cases))
            for name in order:
                ms, _ = time_case(cases[name],(0,1))
                rows.append(dict(tokens=n, mode=name, repeat=i, wall_ms=ms,
                                 logical_wire_bytes=counts[name], exact_output=exact.get(name)))
    return dict(evidence='ISOLATED_REPRESENTATION_REPLAY',
                limitation='Synthetic features, real pinned weights and CUDA RMSNorm/RoPE. '
                'Dense copies instead of NIXL and paged destination writes. '
                'Host wall time includes stream synchronization. No serving or SLO inference.',
                source_sha256=digest(Path(__file__)), revision=path.name,
                checkpoint_config_sha256=digest(path/'config.json'),
                gpu_ids=[torch.cuda.get_device_name(i) for i in (0,1)],
                rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeat', type=int, default=15)
    a = p.parse_args()
    write(a.out,replay([1024,4096,8192,16384,32768],a.repeat))


if __name__ == '__main__':
    main()
