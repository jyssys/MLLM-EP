"""Native NIXL READ with an explicitly declared partial causal prefix."""

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector


class ExactTextPrefixNixlConnector(NixlPullConnector):
    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        params = request.kv_transfer_params or {}
        frontier = params.get("moe_campaign_text_prefix")
        if frontier is None or not params.get("do_remote_prefill"):
            return super().get_num_new_matched_tokens(request,num_computed_tokens)
        prefix,full = frontier["prefix_tokens"],frontier["full_prompt_tokens"]
        if (not 0<prefix<full or prefix%16 or request.num_prompt_tokens!=full
                or params.get("remote_num_tokens")!=prefix or not params.get("remote_block_ids")):
            raise ValueError("NIXL text prefix receipt differs from the original prompt boundary")
        count = max(0,prefix-num_computed_tokens)
        return count,count>0
