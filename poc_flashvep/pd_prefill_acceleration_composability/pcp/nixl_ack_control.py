"""Correct the completion count for a replicated PCP2 NIXL pull producer."""
import os

from vllm import __version__
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlPullConnector
from vllm.logger import init_logger


logger = init_logger("vllm.composability.pcp_ack_control")


class NixlConnector(NixlPullConnector):
    """Keep rank 0's real completion mandatory. Do not alter NIXL I/O."""

    def __init__(self, vllm_config, role, kv_cache_config):
        parallel = vllm_config.parallel_config
        shape = (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                 parallel.data_parallel_size, parallel.prefill_context_parallel_size,
                 parallel.decode_context_parallel_size)
        if (__version__ != "0.32.0" or shape != (1, 1, 1, 2, 1)
                or vllm_config.kv_transfer_config.kv_role != "kv_producer"
                or not vllm_config.model_config.use_mla
                or vllm_config.cache_config.enable_prefix_caching
                or vllm_config.kv_transfer_config.get_from_extra_config("bidirectional_kv_xfer", False)):
            raise ValueError("PCP ACK control requires v0.32.0, MLA, APC off, pull producer TP1/PP1/DP1/PCP2/DCP1")
        super().__init__(vllm_config, role, kv_cache_config)
        self._audit = os.environ.get("COMPOSABILITY_PCP_ACK_AUDIT") == "1"
        self._held = {}
        self._block_owner = {}

    def get_finished_count(self) -> int:
        # The stock connector discards nonzero PCP ranks' send completions.
        # Rank 0 remains the sole source of transfer completion and lease expiry.
        return 1

    def _audit_hold(self, request, block_ids, result):
        if self._audit and result[0]:
            request_id = request.request_id
            ids = {item for group in block_ids for item in group if item != 0}
            if request_id in self._held or ids.intersection(self._block_owner):
                raise RuntimeError("Export refers to blocks already held for another outstanding transfer")
            self._held[request_id] = ids
            self._block_owner.update(dict.fromkeys(ids, request_id))
            logger.info("PCP_KV_HOLD id=%s blocks=%d held_blocks=%d", request_id, len(ids), len(self._block_owner))
        return result

    def request_finished(self, request, block_ids):
        return self._audit_hold(request, (block_ids,), super().request_finished(request, block_ids))

    def request_finished_all_groups(self, request, block_ids):
        return self._audit_hold(request, block_ids, super().request_finished_all_groups(request, block_ids))

    def build_connector_meta(self, scheduler_output):
        if self._audit:
            cached = scheduler_output.scheduled_cached_reqs
            scheduled = [(entry.req_id, entry.block_ids) for entry in scheduler_output.scheduled_new_reqs]
            scheduled.extend(zip(cached.req_ids, cached.new_block_ids, strict=True))
            for request_id, block_ids in scheduled:
                for group in block_ids or ():
                    for block in group:
                        owner = self._block_owner.get(block)
                        if owner is not None and owner != request_id:
                            raise RuntimeError(f"Block {block} reused for {request_id} while transfer from {owner} is pending")
        return super().build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        if self._audit:
            for request_id in connector_output.finished_sending or ():
                if request_id not in self._held:
                    raise RuntimeError(f"Transfer completion did not have a matching outstanding hold: {request_id}")
                block_ids = self._held.pop(request_id)
                for block in block_ids:
                    del self._block_owner[block]
                # The stock scheduler releases the exact request's blocks after
                # our update returns. It does not allocate in between.
                logger.info("PCP_KV_RELEASE_ELIGIBLE id=%s blocks=%d held_blocks=%d",
                            request_id, len(block_ids), len(self._block_owner))
