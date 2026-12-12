"""Common batch identity for sampled scheduler and worker observations."""

from hashlib import blake2s


def batch_key(output):
    start = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
    cache = output.scheduled_cached_reqs
    start.update(zip(cache.req_ids, cache.num_computed_tokens, strict=True))
    rows = tuple((rid, start.get(rid), q) for rid, q in output.num_scheduled_tokens.items())
    return blake2s(repr(rows).encode(), digest_size=12).hexdigest()


def selected(key, stride):
    return stride > 0 and int(key[:8], 16) % stride == 0
