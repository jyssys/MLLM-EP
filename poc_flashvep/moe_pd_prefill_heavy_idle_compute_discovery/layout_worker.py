"""Read Qwen3 placement and optionally reuse the prior native NIXL READ observer."""

from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path

import torch

from ..pd_resource_complementary_parallelism.kernel_worker import KernelActivityWorker


def storage_bytes(tensors):
    stores = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        stores[(str(tensor.device),storage.data_ptr())] = storage.nbytes()
    return sum(stores.values())


class LayoutWorker(KernelActivityWorker):
    def study_moe_layout(self, directory=None):
        from vllm.distributed.parallel_state import get_dp_group,get_ep_group,get_tp_group

        model = self.get_model()
        blocks = list(model.model.layers)
        moe = blocks[0].mlp.experts
        experts = moe.routed_experts
        local = moe.expert_map
        physical = list(range(experts.w13_weight.shape[0])) if local is None else [
            i for i,e in enumerate(local.tolist()) if e>=0]
        groups = {}
        for key,group in (("dp",get_dp_group()),("ep",get_ep_group()),("tp",get_tp_group())):
            comm = group.device_communicator
            all2all = getattr(comm,"all2all_manager",None)
            groups[key] = {"ranks":group.ranks,"rank_in_group":group.rank_in_group,
                           "backend":type(all2all).__name__ if all2all is not None else None}
        params = tuple(model.parameters())
        free,total = torch.cuda.mem_get_info()
        value = {"groups":groups,"loaded_model_layers":len(blocks),"owned_routed_ids_layer0":physical,
                "expert_map_layer0":local.tolist() if local is not None else None,
                "logical_experts":blocks[0].mlp.n_logical_experts,"placement":str(moe.expert_placement_strategy),
                "w13_shape":list(experts.w13_weight.shape),"w2_shape":list(experts.w2_weight.shape),
                "w13_dtype":str(experts.w13_weight.dtype),"quant_method":type(experts.quant_method).__name__,
                "weight_storage_bytes":storage_bytes(params),
                "kv_storage_bytes":storage_bytes(data for data in self.model_runner.kv_caches if data is not None),
                "observed_cuda_allocated_bytes":torch.cuda.memory_allocated(),
                "observed_cuda_reserved_bytes":torch.cuda.memory_reserved(),
                "observed_device_used_bytes":total-free,"total_device_bytes":total,
                "num_gpu_blocks":self.model_runner.cache_config.num_gpu_blocks}
        if directory:
            # Native DP multicasts utility calls but returns only the first engine's reply.
            dp_rank,tp_rank = groups["dp"]["rank_in_group"],groups["tp"]["rank_in_group"]
            with (Path(directory)/f"rank-{dp_rank}-tp-{tp_rank}.json").open("x") as file:
                json.dump(value,file)
                file.write("\n")
        return value

    def study_nixl_begin(self, source, output):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import NixlPullConnectorWorker

        worker = get_kv_transfer_group().connector_worker
        if (not isinstance(worker,NixlPullConnectorWorker) or worker.world_size!=1 or worker.use_host_buffer
                or worker.vllm_config.kv_transfer_config.kv_role!="kv_consumer"):
            raise ValueError("NIXL observation requires the TP1 direct-device D consumer")
        spec = spec_from_file_location("moe_replay_prior_nixl_read", source)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        observer = module.NixlReadObserver(worker,Path(output))
        observer.install()
        self._moe_nixl_observer = observer
        return observer.receipt()

    def study_nixl_end(self):
        observer = self._moe_nixl_observer
        for instance,hook,original in (
            (observer.worker,"_read_blocks",observer.read_blocks),
            (observer.agent,"transfer",observer.post_read),
            (observer.agent,"check_xfer_state",observer.check_state),
            (observer.agent,"get_xfer_telemetry",observer.get_telemetry),
            (observer.worker,"_handle_failed_transfer",observer.handle_failure),
            (observer.worker,"get_finished",observer.get_finished),
        ):
            setattr(instance,hook,original)
        return observer.flush()
