"""Check selected resident KV pages after serial and concurrent stage replay."""

from unittest.mock import patch

from ..sd_pdv_phase7.common import write
from . import replay


def kv_receipt(engine):
    import torch

    r=engine.runner
    selected=engine.frozen_batch.idx_mapping_np.tolist()
    data=[]
    seen=set()
    n_bytes=0
    n_pages=0
    for g,group in enumerate(r.kv_cache_config.kv_cache_groups):
        if r.block_tables.block_sizes[g]!=r.kernel_block_sizes[g]:
            raise RuntimeError('KV probe needs aligned manager and kernel page sizes.')
        tables=r.block_tables.input_block_tables[g][:len(selected)].cpu()
        ids=set()
        for i,idx in enumerate(selected):
            length=int(r.block_tables.num_blocks.np[g,idx])
            owned=[int(x) for x in tables[i,:length].tolist() if x>0]
            ids.update(owned[:1]+owned[-2:])
        if not ids:
            continue
        ids=sorted(ids)
        for name in sorted(group.layer_names):
            layer=r.compilation_config.static_forward_context[name]
            cache=layer.kv_cache
            if not isinstance(cache,torch.Tensor) or cache.ndim<4 or max(ids)>=cache.shape[0]:
                raise RuntimeError('The KV probe does not recognize the mapped layer cache.')
            key=(cache.data_ptr(),tuple(ids))
            if key in seen:
                continue
            seen.add(key)
            block=cache[ids].detach().cpu().contiguous()
            n_bytes+=block.numel()*block.element_size()
            n_pages+=len(ids)
            data.append(block)
    if not n_pages:
        raise RuntimeError('No active resident pages were available to the KV probe.')
    return dict(pages_across_layers=n_pages,bytes=n_bytes,layer_views=len(seen),sha256=replay.cpu_hash(data))


def main():
    import torch

    engines={}

    class Instrumented(replay.Engine):
        def __init__(self,a,name):
            super().__init__(a,name)
            engines[name]=self

        def describe(self,b):
            self.frozen_batch=b
            return super().describe(b)

    def run(a,path,stages,baselines,metadata):
        refs={s:replay.stage_hash(s,v) for s,v in baselines.items()}
        torch.cuda.synchronize()
        timer=replay.Timing(0)
        rows=[]
        for i,mode in enumerate(('DV','VD','C_DV','C_VD','DV')):
            test=timer.measure(stages,mode,i,refs)
            rows.append(dict(mode=mode,exact=test['exact'],kv={s:kv_receipt(e) for s,e in engines.items()}))
        for row in rows:
            row['kv_exact_vs_serial']=all(row['kv'][s]==rows[0]['kv'][s] for s in engines)
        write(path.with_suffix('.kv_check.json'),dict(trials=rows,meta=metadata,
            evidence='SAMPLED_RESIDENT_KV_PAGES_OFFLINE',
            selection='First retained page and last two owned pages per request and group. All bound layer views.'))

    with patch.object(replay,'Engine',Instrumented),patch.object(replay,'measured_pair',run):
        replay.main()


if __name__ == '__main__':
    main()
