"""Save token and cache state from short correctness-only runs."""

from functools import wraps
import json
import os
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker as NativeWorker

from .placement import Worker as PlacedWorker


class Audit:
    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        r = self.model_runner
        path = Path(os.environ["SD2_ROUND_TRACE"])
        gather = r.gather_batch_req_state
        sample = r.sample
        finish = r.finish_requests
        spec = r.speculator
        step = 0
        self._sd2_batch = None

        def append(kind, rows):
            with path.open("a") as stream:
                stream.write(json.dumps(dict(kind=kind, step=step, rows=rows))+"\n")

        @wraps(gather)
        def capture(scheduler, dummy):
            nonlocal step
            b, n = gather(scheduler,dummy)
            self._sd2_batch = b if not dummy else None
            if not dummy:
                step += 1
            return b,n

        @wraps(sample)
        def sampled(*args, **kwargs):
            out, ns, nr = sample(*args,**kwargs)
            if self._sd2_batch is not None:
                batch=args[1] if len(args)>1 else kwargs["input_batch"]
                # This intentional readback is not available to the scheduler.
                rejected = nr.cpu().tolist()
                count = ns.cpu().tolist()
                ids = out.sampled_token_ids.cpu().tolist()
                inputs = batch.input_ids[:batch.num_tokens].cpu().tolist()
                pos = batch.positions[:batch.num_tokens].cpu().tolist()
                qsl = batch.query_start_loc_np.tolist()
                groups = r.block_tables.num_blocks.np
                rows=[]
                for i, rid in enumerate(batch.req_ids):
                    start,end=qsl[i:i+2]
                    d=(int(batch.num_draft_tokens_per_req[i])
                       if batch.num_draft_tokens_per_req is not None else 0)
                    rows.append(dict(request=rid, computed=int(batch.num_computed_tokens_np[i]),
                                     used_positions=pos[start:end],
                                     input_suffix=inputs[max(start,end-d):end],
                                     verified=d,count=count[i],rejected=rejected[i],
                                     committed=ids[i][:count[i]],
                                     block_counts=[int(x) for x in groups[:,batch.idx_mapping_np[i]]]))
                append("sample",rows)
            return out,ns,nr

        @wraps(finish)
        def finished(scheduler):
            if scheduler.finished_req_ids:
                append("finish",sorted(scheduler.finished_req_ids))
            return finish(scheduler)

        r.gather_batch_req_state=capture
        r.sample=sampled
        r.finish_requests=finished
        if spec is not None:
            propose=spec.propose

            @wraps(propose)
            def proposal(*args,**kwargs):
                out=propose(*args,**kwargs)
                if self._sd2_batch is not None and not kwargs.get("dummy_run"):
                    batch=args[0] if args else kwargs["input_batch"]
                    ids=out.detach().cpu().tolist()
                    append("draft",[dict(request=req, ids=ids[i])
                                    for i,req in enumerate(batch.req_ids)])
                return out

            spec.propose=proposal


class Worker(Audit,NativeWorker):
    pass


class PlacedAuditWorker(Audit,PlacedWorker):
    pass
