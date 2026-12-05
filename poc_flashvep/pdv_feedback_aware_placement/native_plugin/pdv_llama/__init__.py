def register():
    from vllm import ModelRegistry
    ModelRegistry.register_model("LlemmaStepReward", "pdv_llama.model:LlemmaStepReward")
