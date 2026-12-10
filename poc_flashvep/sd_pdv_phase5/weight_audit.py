"""Record actual GPU parameter storage before warm-up."""

from collections import Counter
import json
import os

from vllm.v1.worker.gpu_worker import Worker as NativeWorker


def storage(model):
    result={}
    if model is not None:
        for param in model.parameters():
            item=param.untyped_storage()
            device=str(param.device)
            result[device,item.data_ptr()]=item.nbytes()
    return result


def size(tensors):
    values=Counter()
    for (device,_),extent in tensors.items():
        values[device]+=extent
    return dict(values)


class WeightAudit:
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        runner=self.model_runner
        spec=getattr(runner,"speculator",None)
        target=storage(runner.get_model())
        draft_model=getattr(spec,"model",None)
        draft=storage(draft_model)
        shared={key:value for key,value in draft.items() if key in target}
        shard_modules=Counter()
        for module in draft_model.modules() if draft_model is not None else ():
            tp=getattr(module,"tp_size",None)
            if isinstance(tp,int) and any(True for _ in module.parameters(recurse=False)):
                shard_modules[f"{type(module).__name__}:tp{tp}"]+=1
        cfg=getattr(self.vllm_config,"speculative_config",None)
        draft_parallel=getattr(cfg,"draft_parallel_config",None)
        print("SD5 WEIGHT_STORAGE "+json.dumps(dict(
            visible_uuids=os.environ.get("CUDA_VISIBLE_DEVICES"),worker_device=str(self.device),
            target_tp=self.vllm_config.parallel_config.tensor_parallel_size,
            configured_draft_tp=getattr(draft_parallel,"tensor_parallel_size",None),
            target_bytes=size(target),draft_visible_bytes=size(draft),
            alias_bytes=size(shared),unique_bytes=size(target|draft),
            draft_tp_parameter_modules=dict(shard_modules)),sort_keys=True),flush=True)
        return result


class Worker(WeightAudit,NativeWorker):
    pass
