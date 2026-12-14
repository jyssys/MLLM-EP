"""Producer-only state writers for the pinned TP1 BF16 runtime."""

from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from inspect import signature
import logging

import torch


LOG = logging.getLogger(__name__)


def require_eagle_sink(spec):
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.models.llama import LlamaAttention

    model = spec.model.model
    if len(model.layers) != 1 or spec.method != 'eagle3':
        raise ValueError('The EAGLE sink writer supports only the single-layer EAGLE3 checkpoint.')
    layer = model.layers[0]
    attn = layer.self_attn
    if (type(attn) is not LlamaAttention or attn.qkv_proj.weight.dtype != torch.bfloat16
            or get_tensor_model_parallel_world_size() != 1
            or attn.attn.kv_sharing_target_layer_name is not None):
        raise ValueError('The writer requires unshared Llama attention with TP1 BF16 draft KV.')
    return layer, attn


def eagle_write(spec, input_batch, slots, last_hidden, aux, sampled, rejected,
                last_sampled, next_prefill, *, metadata=None, align=False):
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import prepare_prefill_inputs

    layer = spec.model.model.layers[0]
    attn = layer.self_attn
    prepare_prefill_inputs(spec.last_token_indices, spec.current_draft_step,
                           spec.input_buffers, input_batch, sampled, rejected,
                           last_sampled, next_prefill, spec.max_num_reqs)
    n = input_batch.num_tokens_after_padding if align else input_batch.num_tokens
    ids = spec.input_buffers.input_ids[:n]
    positions = spec.input_buffers.positions[:n]
    hidden = spec.model.combine_hidden_states(torch.cat([t[:n] for t in aux], dim=-1)) if aux else last_hidden[:n]
    ctx = nullcontext()
    if align:
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.config import CUDAGraphMode
        spec.hidden_states[:n].copy_(hidden)
        hidden = spec.hidden_states[:n]
        ctx = set_forward_context(metadata, spec.vllm_config, num_tokens=n, slot_mapping=slots,
                                  cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                  batch_descriptor=BatchDescriptor(num_tokens=n))
    with ctx:
        embeds = spec.model.embed_input_ids(ids)
        if align and spec.supports_mm_inputs:
            spec.inputs_embeds[:n].copy_(embeds)
            embeds = spec.inputs_embeds[:n]
        embeds = layer.input_layernorm(embeds)
        hidden, _ = layer._residual_norm(hidden_states=hidden)
        # Keep the native packed projection and RoPE to preserve the arithmetic.
        qkv, _ = attn.qkv_proj(torch.cat([embeds, hidden], dim=-1))
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], -1)
        _, k = attn.rotary_emb(positions, q, k)
        store = attn.attn
        store.impl.do_kv_cache_update(store, k.view(n, attn.num_kv_heads, attn.head_dim),
                                      v.view(n, attn.num_kv_heads, attn.head_dim),
                                      store.kv_cache, slots[store.layer_name][:input_batch.num_tokens])


def dflash_write(spec, input_batch, slots, last_hidden, aux):
    n = input_batch.num_tokens
    hidden = spec.model.combine_hidden_states(torch.cat([t[:n] for t in aux], dim=-1)) if aux else last_hidden[:n]
    draft_layers = spec.model.get_draft_kv_cache_layer_names()
    spec.model.precompute_and_store_context_kv(hidden, input_batch.positions[:n],
                                               [slots[name][:n] for name in draft_layers])


def eagle_slots(spec, mapping, count):
    attn = spec.model.model.layers[0].self_attn.attn
    cache = attn.kv_cache
    if cache.ndim != 4 or cache.shape[-1] != 2 * attn.head_size:
        raise ValueError('The shadow check expects the pinned FLASH_ATTN KV layout.')
    slots = mapping[attn.layer_name][:count].long()
    slots = slots[slots >= 0]
    blocks, offsets = slots // cache.shape[2], slots % cache.shape[2]
    return cache[blocks, :, offsets, :]


def kv_difference(candidate, reference, head):
    mismatch=candidate.view(torch.int16)!=reference.view(torch.int16)
    dif=(candidate.float()-reference.float()).abs()
    return dict(rows=reference.shape[0], bytes=reference.nbytes,
                exact=not bool(mismatch.any().item()),
                changed_rows=int(mismatch.flatten(1).any(1).sum().item()),
                key_bit_differences=int(mismatch[...,:head].sum().item()),
                value_bit_differences=int(mismatch[...,head:].sum().item()),
                max_abs_key=float(dif[...,:head].max().item()),
                max_abs_value=float(dif[...,head:].max().item()),
                rmse=float(dif.square().mean().sqrt().item()),
                nonfinite=int((~torch.isfinite(dif)).sum().item()))


def native_kv_boundary(spec, state):
    """Exit native large-prefill execution immediately after its only draft KV write."""
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

    _, attn = require_eagle_sink(spec)
    store=attn.attn
    if (store.attn_backend.forward_includes_kv_cache_update
            or spec.on_prefill_end.__func__ is not TargetDependentARSpeculator.on_prefill_end):
        raise ValueError('The native prefix exit requires a separate write and no post-prefill hook.')
    armed=ContextVar('sd13_native_kv_boundary',default=False)
    original=store.impl.do_kv_cache_update

    class NativeKVReady(Exception):
        pass

    def stop_after_write(layer, key, value, cache, slots):
        original(layer,key,value,cache,slots)
        if armed.get() and layer is store and not torch.cuda.is_current_stream_capturing():
            raise NativeKVReady

    store.impl.do_kv_cache_update=stop_after_write
    state['native_prefix_exits']=0

    def run(propose, args, options):
        mark=armed.set(True)
        try:
            propose(*args,**(options | {'num_speculative_tokens':0,'is_profile':True}))
        except NativeKVReady:
            state['native_prefix_exits']+=1
            if state['native_prefix_exits']==1:
                LOG.warning('SD13 reused the native Draft KV write and exited at %d producer rows',
                            args[0].num_tokens)
        else:
            state['fallback']+=1
        finally:
            armed.reset(mark)

    return run


def install(runner, variant, *, shadow=False, shadow_prefill_only=False):
    """Change only live producer-prefill iterations. Keep the DV worker native."""
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    spec = runner.speculator
    if spec is None or spec.dp_size != 1 or getattr(spec, 'pcp_manager', None) is not None:
        raise ValueError('Unsupported producer configuration.')
    if variant.startswith('eagle_'):
        require_eagle_sink(spec)
    elif variant != 'dflash_context' or type(spec) is not DFlashSpeculator:
        raise ValueError('The context writer requires the pinned DFlash speculator.')
    native = spec.propose
    supports_zero = 'num_speculative_tokens' in signature(native).parameters
    state = {'writer': variant, 'activated': 0, 'rows': 0, 'fallback': 0, 'shadow': []}
    prefix = native_kv_boundary(spec,state) if variant=='eagle_native_prefix' else None
    skip_projection = False
    if variant == 'eagle_sync':
        sample = spec.sample_draft

        @wraps(sample)
        def sample_only_if_consumed(hidden, *args, **kwargs):
            if skip_projection:
                return torch.zeros(hidden.shape[0], device=hidden.device, dtype=torch.int64)
            return sample(hidden, *args, **kwargs)

        spec.sample_draft = sample_only_if_consumed

    @wraps(native)
    def propose(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, **kwargs):
        args=(input_batch,attn_metadata,slot_mappings,last_hidden_states,aux_hidden_states,
              num_sampled,num_rejected,last_sampled,next_prefill_tokens,temperature,seeds)
        large = input_batch.num_tokens > (spec.vllm_config.compilation_config.max_cudagraph_capture_size or 0)
        if (kwargs.get('dummy_run') or kwargs.get('is_profile') or kwargs.get('mm_inputs')
                or not input_batch.is_prefilling_np.all() or (prefix is not None and not large)):
            state['fallback'] += int(not kwargs.get('dummy_run'))
            return native(*args,**kwargs)
        state['activated'] += 1
        state['rows'] += input_batch.num_tokens
        if variant in ('eagle_zero', 'eagle_sync'):
            nonlocal skip_projection
            if not supports_zero:
                raise RuntimeError('Pinned K=0 control is unavailable.')
            kwargs['num_speculative_tokens'] = 0
            skip_projection = variant == 'eagle_sync'
            try:
                return native(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                              aux_hidden_states, num_sampled, num_rejected, last_sampled,
                              next_prefill_tokens, temperature, seeds, **kwargs)
            finally:
                skip_projection = False
        if variant in ('eagle_sink','eagle_sink_aligned','eagle_native_prefix'):
            if prefix is not None:
                prefix(native,args,kwargs)
            else:
                eagle_write(spec, input_batch, slot_mappings, last_hidden_states, aux_hidden_states,
                            num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                            metadata=attn_metadata, align=variant=='eagle_sink_aligned')
            if shadow and len(state['shadow']) < 12:
                # Native AR draft steps reuse the slot-mapping workspace.
                attn_name = spec.model.model.layers[0].self_attn.attn.layer_name
                frozen = {attn_name: slot_mappings[attn_name][:input_batch.num_tokens].clone()}
                candidate = eagle_slots(spec, frozen, input_batch.num_tokens)
                if shadow_prefill_only:
                    native(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                           aux_hidden_states, num_sampled, num_rejected, last_sampled,
                           next_prefill_tokens, temperature, seeds,
                           **(kwargs | {'num_speculative_tokens': 0, 'is_profile': True}))
                    eager = eagle_slots(spec, frozen, input_batch.num_tokens)
                else:
                    eager = None
                reference_options = kwargs | {'num_speculative_tokens': 0} if shadow_prefill_only else kwargs
                native(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                       aux_hidden_states, num_sampled, num_rejected, last_sampled,
                       next_prefill_tokens, temperature, seeds, **reference_options)
                reference = eagle_slots(spec, frozen, input_batch.num_tokens)
                head=spec.model.model.layers[0].self_attn.head_dim
                receipt=kv_difference(candidate,reference,head)
                if eager is not None:
                    receipt.update(reference='NATIVE_K0_PREFILL',
                                   candidate_vs_eager=kv_difference(candidate,eager,head),
                                   eager_vs_native=kv_difference(eager,reference,head))
                state['shadow'].append(receipt)
        else:
            dflash_write(spec, input_batch, slot_mappings, last_hidden_states, aux_hidden_states)
        result = spec.draft_tokens[:input_batch.num_reqs]
        return result.fill_(-1)

    spec.propose = propose
    runner.sd13_producer = state
