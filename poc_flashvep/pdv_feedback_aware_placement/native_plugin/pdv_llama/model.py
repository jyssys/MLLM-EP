"""Native Llama pooling with the public Llemma checkpoint's reward calculation."""
import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.pooler.activations import PoolerIdentity
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.model_executor.models.llama import LlamaForCausalLM


@default_pooling_type(tok_pooling_type="STEP")
class LlemmaStepReward(LlamaForCausalLM):
    is_pooling_model = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = vllm_config.model_config.pooler_config
        assert cfg is not None and cfg.step_tag_id == 8094
        self.pooler = pooler_for_token_classify(cfg, classifier=self.reward, act_fn=PoolerIdentity())

    def reward(self, hidden):
        # The public SPEX fork scores selected delimiter rows only. It takes
        # sigmoid of the mean vocabulary logit after the BF16 projection.
        w = self.lm_head.weight
        partial = torch.nn.functional.linear(hidden.to(w.dtype), w)
        vocab = tensor_model_parallel_all_gather(partial)[..., :self.config.vocab_size]
        positive = vocab.mean(dim=-1).sigmoid().float()
        return torch.stack((1 - positive, positive), dim=-1)
