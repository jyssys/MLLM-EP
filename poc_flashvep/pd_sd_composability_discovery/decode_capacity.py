"""Check residency for Decode bursts whose P-side KV is staged before submission."""

from math import ceil


def resident_budget(layouts, inputs, outputs, lookahead=0):
    ranks = [rank for role, group in layouts.items() if role.startswith(("P", "D")) for rank in group]
    if not ranks or any(len(rank["cache_groups"]) != 1 for rank in ranks):
        raise ValueError("Decode burst residency requires one native cache group on each P/D worker")
    block_sizes = {rank["cache_groups"][0]["block_tokens"] for rank in ranks}
    if len(block_sizes) != 1:
        raise ValueError("Decode burst residency requires a common cache block size")
    block_tokens = block_sizes.pop()
    p_blocks = sum(ceil(tokens / block_tokens) for tokens in inputs)
    d_blocks = sum(ceil((prompt + output + lookahead) / block_tokens)
                   for prompt, output in zip(inputs, outputs, strict=True))
    p_available = min(rank["cache_num_blocks"] - 1 for role, group in layouts.items()
                      if role.startswith("P") for rank in group)
    d_available = min(rank["cache_num_blocks"] - 1 for role, group in layouts.items()
                      if role.startswith("D") for rank in group)
    return {"block_tokens": block_tokens, "lookahead_tokens": lookahead,
            "p_required_blocks": p_blocks, "d_required_blocks": d_blocks,
            "p_available_blocks": p_available, "d_available_blocks": d_available,
            "resident": p_blocks <= p_available and d_blocks <= d_available}
