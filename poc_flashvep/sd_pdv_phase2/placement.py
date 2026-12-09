"""Two-device V2 runner for text-only greedy independent drafting on one node."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import wraps
import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers import rotary_embedding
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu import model_runner as native
from vllm.v1.worker.gpu.attn_utils import (
    get_shared_kv_cache_layers, map_kv_caches_to_kernel_blocks, bind_kv_cache_to_layers,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator
from vllm.v1.worker.gpu_worker import Worker as GPUWorker
from vllm.v1.worker.utils import allocate_kv_cache

LOG = logging.getLogger(__name__)


def parameter_storage_bytes(model):
    storages={(p.device,p.untyped_storage().data_ptr()):p.untyped_storage().nbytes()
              for p in model.parameters()}
    return sum(storages.values())


class PeerBuffer:
    """Pack one batch into one persistent peer-copy buffer."""
    def __init__(self, source, dest):
        self.source = source
        self.dest = dest
        self.capacity = 0

    def copy(self, tensors):
        offsets = {}
        length = 0
        for name,t in tensors.items():
            length = (length+15)&~15
            offsets[name] = length
            length += t.nbytes
        if length > self.capacity:
            self.capacity = 1 << max(12,(length-1).bit_length())
            self.src = torch.empty(self.capacity,dtype=torch.uint8,device=self.source)
            self.dst = torch.empty(self.capacity,dtype=torch.uint8,device=self.dest)

        def view(packed, name, tensor):
            start=offsets[name]
            return packed[start:start+tensor.nbytes].view(tensor.dtype).view(tensor.shape)

        with torch.cuda.device(self.source):
            mids=[view(self.src,k,t) for k,t in tensors.items()]
            torch._foreach_copy_(mids,list(tensors.values()),non_blocking=True)
        self.dst[:length].copy_(self.src[:length],non_blocking=True)
        return {k:view(self.dst,k,t) for k,t in tensors.items()},length


def split_cache_layout(config, draft_layers):
    """Make two layer-outermost allocations with the same logical block IDs."""
    groups = {}
    for group in config.kv_cache_groups:
        for layer in group.layer_names:
            spec = group.kv_cache_spec
            groups[layer] = spec.kv_cache_specs[layer] if isinstance(
                spec, UniformTypeKVCacheSpecs) else spec
    sizes = [0, 0]
    by_owner = [[], []]
    for tensor in config.kv_cache_tensors:
        for remote in (0, 1):
            layers = [name for name in tensor.layers if (name in draft_layers) == bool(remote)]
            if not layers:
                continue
            if tensor.host_resident or any(not isinstance(groups[name], FullAttentionSpec)
                                           for name in layers):
                raise ValueError("Phase II placement requires device-resident full attention")
            if tensor.layer_stride != config.num_blocks*tensor.block_stride:
                raise ValueError("Use a layer-outermost layout with dense pages")
            if any(groups[name].page_size_bytes != tensor.block_stride for name in layers):
                raise ValueError("Padded KV pages are not supported")
            by_owner[remote].append(replace(tensor, offset=sizes[remote], layers=layers))
            sizes[remote] += len(layers)*tensor.layer_stride
    if not all(sizes):
        raise ValueError("Target and drafter must both own KV layers")
    return tuple(replace(config, kv_cache_tensors=[replace(t, size=size) for t in tensors])
                 for size, tensors in zip(sizes, by_owner, strict=True))


class PlacementMixin:
    def __init__(self, config, target, draft):
        self.target = target
        self.draft_workspace = workspace.WorkspaceManager(draft)
        self.draft_stream = torch.cuda.Stream(device=draft)
        self.target_blocks = None
        self.copy_steps = self.target_to_draft_bytes = self.draft_to_target_bytes = 0
        self.max_proposal_batch = 0
        self.feature_bytes = 0
        self.feature_mode = os.environ.get("SD2_FEATURE_TRANSPORT", "required")
        self.peer = (PeerBuffer(target,draft)
                     if os.environ.get("SD2_PEER_TRANSPORT") == "packed" else None)
        self.mirror = os.environ.get("SD2_BLOCK_TRANSPORT", "mirror") == "mirror"
        with torch.cuda.device(draft):
            super().__init__(config, draft)
        # Initialization ran on the original device stream.
        self.draft_stream.wait_stream(torch.cuda.current_stream(draft))

    @contextmanager
    def draft_scope(self):
        saved = workspace._manager
        workspace._manager = self.draft_workspace
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.draft_stream):
                yield
        finally:
            workspace._manager = saved

    def load_model(self, target_model):
        # RoPE modules are interned process-wide without a device key.
        # Do not bind the Draft's compiled graph to Target-owned buffers.
        with self.draft_scope(), patch.object(rotary_embedding, "_ROPE_DICT", {}):
            loader_target = target_model
            if self.method in ("eagle3", "dflash"):
                # Native EAGLE3/DFlash may reuse Target embeddings and its LM head.
                # Copy those exact parameters once. Do not move Target's modules.
                embed, head = target_model.model.embed_tokens, target_model.lm_head
                memo = {}
                for module in (embed, head):
                    for par in module.parameters():
                        if id(par) not in memo:
                            memo[id(par)] = torch.nn.Parameter(par.detach().to(self.device),
                                                                requires_grad=False)
                    for buf in module.buffers():
                        if id(buf) not in memo:
                            memo[id(buf)] = buf.to(self.device)
                loader_target = SimpleNamespace(
                    model=SimpleNamespace(embed_tokens=deepcopy(embed, memo)),
                    lm_head=deepcopy(head, memo),
                )
                LOG.warning("SD2 feature draft copied Target embedding/head inputs: %d bytes",
                            sum(t.nbytes for t in memo.values() if isinstance(t, torch.Tensor)))
            super().load_model(loader_target)
            if {p.device for p in self.model.parameters()} != {self.device}:
                raise RuntimeError("Draft weights did not load on the configured GPU")
            foreign = [name for name, buf in self.model.named_buffers()
                       if buf.is_cuda and buf.device != self.device]
            if foreign:
                raise RuntimeError(f"Draft graph retained foreign CUDA buffers: {foreign}")
        LOG.warning("SD2 placement target=%s draft=%s draft_layers=%s target_weight_bytes=%d draft_weight_bytes=%d",
                    self.target,self.device,len(self.draft_attn_layer_names),
                    parameter_storage_bytes(target_model),parameter_storage_bytes(self.model))

    def set_attn(self, model_state, kv_cache_config, block_tables, target_buffers, target_groups):
        self.target_blocks = block_tables
        with self.draft_scope():
            draft_tables = BlockTables(
                block_sizes=block_tables.block_sizes,
                max_num_reqs=block_tables.max_num_reqs,
                max_num_batched_tokens=block_tables.max_num_batched_tokens,
                max_num_blocks_per_group=[x.gpu.shape[1] for x in block_tables.block_tables],
                device=self.device, slot_mapping_enabled=block_tables._slot_mapping_enabled,
            )
            super().set_attn(model_state, kv_cache_config, draft_tables, target_buffers, target_groups)
            if self.method == "eagle3":
                self.target_input_buffers = InputBuffers(
                    self.max_num_reqs, self.max_num_tokens, self.device)
                self.target_attn_groups = self.attn_groups
        if self.mirror:
            write = block_tables.append_block_ids
            flush = block_tables.apply_staged_writes
            dirty = False

            def append(req_index, new_ids, overwrite):
                nonlocal dirty
                write(req_index, new_ids, overwrite)
                draft_tables.redirect_writes_to_null_block = block_tables.redirect_writes_to_null_block
                # Native scheduling allocates the block IDs once. Both devices retain the same IDs.
                draft_tables.append_block_ids(req_index, new_ids, overwrite)
                dirty = True

            def fill():
                nonlocal dirty
                flush()
                if dirty:
                    with self.draft_scope():
                        draft_tables.apply_staged_writes()
                    dirty = False

            block_tables.append_block_ids = append
            block_tables.apply_staged_writes = fill

    def init_cudagraph_manager(self, cudagraph_mode):
        with self.draft_scope():
            return super().init_cudagraph_manager(cudagraph_mode)

    def capture(self):
        with self.draft_scope():
            result = super().capture()
            self.draft_workspace.lock()
            return result

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                temperature, seeds, **kwargs):
        sent_bytes = 0
        fields=("input_ids","positions","idx_mapping","query_start_loc","seq_lens")
        payload={name:getattr(input_batch,name) for name in fields}
        payload.update(rejected=num_rejected,last=last_sampled,temp=temperature,seeds=seeds)
        aux_keys=[]
        if self.method!="draft_model":
            payload.update(sampled=num_sampled,next=next_prefill_tokens)
            if aux_hidden_states:
                for i,tensor in enumerate(aux_hidden_states):
                    name=f"aux{i}"
                    payload[name]=tensor
                    aux_keys.append(name)
            if not aux_keys or self.feature_mode=="full_payload":
                payload["final"]=last_hidden_states
        feature_bytes=sum(payload[key].nbytes for key in aux_keys)
        if "final" in payload:
            feature_bytes+=payload["final"].nbytes

        with self.draft_scope():
            if self.peer is not None:
                received,sent_bytes=self.peer.copy(payload)
            else:
                received={name:t.to(self.device,non_blocking=True) for name,t in payload.items()}
                sent_bytes=sum(t.nbytes for t in payload.values())
            batch = replace(input_batch, **{name:received[name] for name in fields})
            if (self.mirror and self.target_blocks is not None
                    and not kwargs.get("skip_attn_for_dummy_run")):
                if kwargs.get("dummy_run"):
                    self.block_tables.get_dummy_block_tables(batch.num_reqs_after_padding)
                else:
                    self.block_tables.gather_block_tables(batch.idx_mapping, batch.num_reqs_after_padding)
            elif self.target_blocks is not None and not kwargs.get("skip_attn_for_dummy_run"):
                source, dest = self.target_blocks, self.block_tables
                # Native writes to the Target table first. Peer reads wait on that stream.
                for left, right in zip(source.block_tables, dest.block_tables, strict=True):
                    right.gpu.copy_(left.gpu, non_blocking=True)
                    sent_bytes += left.gpu.nbytes
                rows = input_batch.num_reqs_after_padding
                for left, right in zip(source.input_block_tables, dest.input_block_tables,
                                       strict=True):
                    right[:rows].copy_(left[:rows], non_blocking=True)
                    sent_bytes += left[:rows].nbytes
            if self.method == "draft_model":
                # Standalone AR does not read Target activations or attention metadata.
                proposed = super().propose(
                    batch, None, None, None, None, num_sampled, received["rejected"],
                    received["last"], next_prefill_tokens, received["temp"], received["seeds"], **kwargs)
            else:
                if self.method == "eagle3" and self.target_blocks is not None and not kwargs.get(
                        "skip_attn_for_dummy_run"):
                    # The native prefill graph binds attention metadata to its
                    # Target input buffers at capture time. Stage the current
                    # ragged lengths into the equivalent buffers on the Draft.
                    for field in ("query_start_loc","seq_lens","positions","input_ids"):
                        current=getattr(batch,field)
                        pinned=getattr(self.target_input_buffers,field)
                        pinned[:current.shape[0]].copy_(current,non_blocking=True)
                    tables = tuple(t[:batch.num_reqs_after_padding]
                                   for t in self.block_tables.input_block_tables)
                    slots = (self.block_tables.get_dummy_slot_mappings(batch.num_tokens_after_padding)
                             if kwargs.get("dummy_run") else self.block_tables.compute_slot_mappings(
                                 batch.idx_mapping, batch.query_start_loc, batch.positions,
                                 batch.num_tokens_after_padding))
                    attn_metadata = self.model_state.prepare_attn(
                        batch, CUDAGraphMode.FULL, tables, slots, self.attn_groups, self.kv_cache_config)
                    slot_mappings = build_slot_mappings_by_layer(slots, self.kv_cache_config)
                else:
                    attn_metadata, slot_mappings = None, None
                # Transfer the native tensors without reducing their precision.
                # Both native heads consume auxiliary layers when they are present.
                aux = [received[k] for k in aux_keys] or None
                proposed = super().propose(
                    batch, attn_metadata, slot_mappings, received.get("final"),aux,
                    received["sampled"],received["rejected"],received["last"],
                    received["next"],received["temp"],received["seeds"],**kwargs)
            target_tokens = proposed.to(self.target, non_blocking=True)
        if not kwargs.get("dummy_run") and not kwargs.get("is_profile"):
            self.copy_steps += 1
            self.target_to_draft_bytes += sent_bytes
            self.draft_to_target_bytes += target_tokens.nbytes
            self.feature_bytes += feature_bytes
            self.max_proposal_batch = max(self.max_proposal_batch, input_batch.num_reqs)
            if self.copy_steps in (1, 64) or self.copy_steps % 1024 == 0:
                LOG.warning("SD2 peer steps=%d target_to_draft_bytes=%d draft_to_target_bytes=%d max_batch=%d feature_bytes=%d",
                            self.copy_steps, self.target_to_draft_bytes, self.draft_to_target_bytes,
                            self.max_proposal_batch, self.feature_bytes)
        return target_tokens


class PlacedDraft(PlacementMixin, StandaloneARSpeculator):
    pass


class PlacedEagle(PlacementMixin, EagleSpeculator):
    pass


class PlacedDFlash(PlacementMixin, DFlashSpeculator):
    pass


def device_descriptors(native_descriptors, cache_values):
    """Assign each local NIXL descriptor to the GPU that owns its storage."""
    flat = np.asarray(native_descriptors)
    addresses = flat[:, 0]
    end_addresses = addresses + flat[:, 1]
    known = np.zeros(len(flat), dtype=bool)
    regions = set()
    for tensor in cache_values:
        storage = tensor.untyped_storage()
        regions.add((storage.data_ptr(), storage.nbytes(), tensor.device.index))
    for start, size, device in sorted(regions):
        present = (addresses >= start) & (end_addresses <= start+size)
        if np.any(known & present):
            raise RuntimeError("Overlapping physical registration regions")
        flat[present, 2] = device
        known |= present
    if not known.all():
        raise RuntimeError("NIXL descriptor points outside registered device storage")
    return flat


class PlacedRunner(native.GPUModelRunner):
    def __init__(self, config, target):
        super().__init__(config, target)
        draft = torch.device("cuda", int(os.environ["SD2_DRAFT_DEVICE"]))
        if (draft == target or not torch.cuda.can_device_access_peer(target.index, draft.index)
                or not torch.cuda.can_device_access_peer(draft.index, target.index)):
            raise ValueError("Placement requires two peer-accessible CUDA devices")
        kind = {StandaloneARSpeculator: PlacedDraft, EagleSpeculator: PlacedEagle,
                DFlashSpeculator: PlacedDFlash}.get(type(self.speculator))
        if (kind is None or
                self.speculative_config.draft_sample_method != "greedy" or
                self.speculative_config.enable_adaptive_verification or self.dp_size != 1 or
                self.parallel_config.world_size != 1 or self.dcp_size != 1 or
                self.cache_config.enable_prefix_caching or config.lora_config is not None):
            raise ValueError("Use a supported native drafter, greedy proposals, TP/PP/DP/CP1, no APC or LoRA")
        self.speculator = kind(config, target, draft)

    def initialize_kv_cache(self, config, *args, **kwargs):
        draft = self.speculator

        def allocate(fctx, kv_config, device, kernel_block_sizes, vllm_config,
                     kv_cache_allocation_context=None, *, block_tables=None, attn_groups=()):
            if kv_cache_allocation_context is not None:
                # Do not register staged storage in an allocator not tested on two devices.
                with kv_cache_allocation_context:
                    return allocate(fctx, kv_config, device, kernel_block_sizes, vllm_config,
                                    block_tables=block_tables, attn_groups=attn_groups)
            layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
            if layout.is_block_outermost or get_shared_kv_cache_layers(vllm_config):
                raise ValueError("Use independent layer-outermost Target and Draft caches")
            left, right = split_cache_layout(kv_config, draft.draft_attn_layer_names)
            target_kv = allocate_kv_cache(left, device, layout, kernel_block_sizes)
            with draft.draft_scope():
                draft_kv = allocate_kv_cache(right, draft.device, layout, kernel_block_sizes)
            raw = target_kv | draft_kv
            bind_kv_cache_to_layers(map_kv_caches_to_kernel_blocks(raw, attn_groups),
                                    fctx, 1, kv_cache_groups=kv_config.kv_cache_groups)
            LOG.warning("SD2 KV placement target=%s bytes=%d draft=%s bytes=%d blocks=%d layout=%s",
                        device, left.kv_cache_tensors[0].size, draft.device,
                        right.kv_cache_tensors[0].size, kv_config.num_blocks, layout.name)
            return raw

        get_connector = native.get_kv_connector

        def connector(vllm_config, caches):
            transfer = vllm_config.kv_transfer_config
            if transfer is None:
                return get_connector(vllm_config, caches)
            if transfer.kv_role != "kv_consumer" or transfer.kv_connector != "NixlConnector":
                raise ValueError("Two-device KV registration only supports NIXL pull consumers")
            worker = get_kv_transfer_group().connector_worker
            original = worker._build_fa_local

            @wraps(original)
            def local_descs(*a, **kw):
                result = device_descriptors(original(*a, **kw), caches.values())
                LOG.warning("SD2 NIXL local descriptor devices: %s", np.unique(result[:,2]).tolist())
                return result

            # The remote producer uses one device. Its metadata is unchanged.
            # This worker registers local reads only. It must not export split storage as a producer.
            worker._build_fa_local = local_descs
            return get_connector(vllm_config, caches)

        with patch.object(native, "init_kv_cache", allocate), patch.object(
                native, "get_kv_connector", connector):
            return super().initialize_kv_cache(config, *args, **kwargs)

class Worker(GPUWorker):
    def _make_model_runner(self):
        if not self.use_v2_model_runner:
            raise ValueError("The Phase II worker requires the V2 model runner")
        return PlacedRunner(self.vllm_config, self.device)
