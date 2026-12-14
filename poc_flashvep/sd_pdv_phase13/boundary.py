"""Diagnostic: export one committed prefix, then resume on the native DV worker."""

import asyncio
import json
from time import monotonic

import aiohttp

from ..pd_prefill_acceleration_composability import benchmark as bench


def committed_descriptor(kv, prompt_len, prefix_len):
    """Limit the logical end and page list to the committed one-token lag."""
    frontier = prompt_len + prefix_len - 1
    remote = kv['remote_num_tokens']
    if remote < frontier or 'remote_block_ids' not in kv:
        raise ValueError('The producer computed fewer rows than the committed frontier.')
    groups=kv['remote_block_ids']
    pages=(frontier+15)//16
    if len(groups)!=1 or not isinstance(groups[0], list) or len(groups[0])<pages:
        raise ValueError('Frontier clipping requires one dense 16-token block group.')
    return kv | dict(remote_num_tokens=frontier,remote_block_ids=[groups[0][:pages]])


def continuation(p_limit, clip=False):
    async def issue(session, model, row, ordinal, scheduled, agg, prefill, decode, tag):
        # The prefill HTTP API exposes its transfer descriptor only in the
        # non-stream result. Do not use these data for a streaming SLO claim.
        if agg or len(prefill) != 1 or len(decode) != 1 or row.get('natural'):
            raise ValueError('The diagnostic requires fixed output on 1P/1DV.')
        if not 1 <= p_limit < row['output_tokens']:
            raise ValueError('Leave a positive output budget for DV.')
        await asyncio.sleep(max(0, scheduled - monotonic()))
        ident = f'{tag}-{ordinal}-{row["id"]}'
        ids, times, chunks = [], [], []
        result = dict(id=row['id'], requested_id=ident, scheduled=scheduled, sent=monotonic(),
                      input_tokens=len(row['prompt']), prompt_sha256=bench.prompt_hash(row['prompt']),
                      expected_output_tokens=row['output_tokens'], natural=False, status='FAILED',
                      output_ids=ids, token_times=times, delivery_chunks=chunks, diagnostic=True,
                      p_target=prefill[0], emitter_target=decode[0])
        payload = bench.completion_body(model, row)
        try:
            result['p_send'] = monotonic()
            # The p_limit=1 control follows the existing native contract.
            p_payload = payload | dict(max_tokens=p_limit, stream=False, stream_options=None,
                                      kv_transfer_params=dict(do_remote_decode=True, do_remote_prefill=False))
            async with session.post(prefill[0] + '/v1/completions', json=p_payload,
                                    headers={'x-request-id': ident + '-P'}) as reply:
                reply.raise_for_status()
                result['p_headers'] = monotonic()
                response = await reply.json()
            result['p_ready'] = monotonic()
            result['p_id'] = response['id']
            result['p_usage'] = response['usage']
            prefix = response['choices'][0]['token_ids']
            if len(prefix) != p_limit or response['choices'][0]['finish_reason'] != 'length':
                raise ValueError('The exported prefix did not match its committed length.')
            kv = response['kv_transfer_params']
            if not kv['do_remote_prefill'] or not bench.count_leaves(kv['remote_block_ids']):
                raise ValueError('Missing native handoff descriptor.')
            result['handoff'] = dict(block_entries=bench.count_leaves(kv['remote_block_ids']),
                                     remote_num_tokens=kv['remote_num_tokens'])
            result['p_output_committed'] = len(prefix) if p_limit > 1 else 0
            if p_limit > 1:
                ids.extend(prefix)
                times.extend([result['p_ready']] * len(prefix))
                chunks.append(len(prefix))
                payload['prompt'] = row['prompt'] + prefix
                payload['max_tokens'] -= len(prefix)
                if clip:
                    kv = committed_descriptor(kv, len(row['prompt']), len(prefix))
                    result['effective_handoff'] = dict(block_entries=bench.count_leaves(kv['remote_block_ids']),
                                                       remote_num_tokens=kv['remote_num_tokens'])
                if not len(row['prompt']) <= kv['remote_num_tokens'] <= len(payload['prompt']):
                    raise ValueError('The sender advertised tokens outside the committed frontier.')
            payload['kv_transfer_params'] = kv
            result['emitter_send'] = monotonic()
            async with session.post(decode[0] + '/v1/completions', json=payload,
                                    headers={'x-request-id': ident + '-emit'}) as reply:
                reply.raise_for_status()
                result['emitter_headers'] = monotonic()
                async for line in reply.content:
                    if not line.startswith(b'data:'):
                        continue
                    stamp = monotonic()
                    if line[5:].strip() == b'[DONE]':
                        result['sse_done'] = True
                        break
                    event = json.loads(line[5:])
                    if event.get('error'):
                        raise RuntimeError('DV closed the stream with a generation error.')
                    if event.get('id'):
                        result['emitter_id'] = event['id']
                    if event.get('usage') is not None:
                        result['usage'] = event['usage']
                    for choice in event.get('choices', []):
                        if choice.get('finish_reason'):
                            result['finish_reason'] = choice['finish_reason']
                        tokens = choice.get('token_ids') or []
                        if tokens:
                            ids.extend(tokens)
                            times.extend([stamp] * len(tokens))
                            chunks.append(len(tokens))
            if (not result.get('sse_done') or result.get('finish_reason') != 'length'
                    or len(ids) != row['output_tokens']
                    or result.get('usage', {}).get('completion_tokens') != payload['max_tokens']
                    or result.get('usage', {}).get('prompt_tokens') != len(payload['prompt'])):
                raise ValueError('The split stream did not satisfy the original token contract.')
            result['status'] = 'OK'
        except (aiohttp.ClientError, TimeoutError, RuntimeError, KeyError, ValueError, TypeError) as error:
            result['error'] = f'{type(error).__name__}: {error}'[:500]
        result['done'] = monotonic()
        return result
    return issue
