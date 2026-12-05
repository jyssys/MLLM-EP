"""Reuse the native PD launcher and select an explicit verifier contract."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys

from ..pd_verification_disaggregation import launch as native


def verifier_command(a, port, gpu, role):
    if role != "v" or a.verifier == "prm":
        cmd = original(a, port, gpu, role)
    else:
        cmd = [sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
               "--host", "127.0.0.1", "--port", str(port), "--model", str(a.prm),
               "--served-model-name", "prm", "--dtype", "bfloat16", "--max-model-len", str(a.v_context),
               "--max-num-batched-tokens", str(a.v_batch), "--max-num-seqs", str(a.v_seqs),
               "--block-size", str(a.block), "--kv-cache-memory-bytes", str(a.v_kv*2**30),
               # V also starts after a resident generator in colocation arms.
               # Its explicit KV byte budget is unchanged across placements.
               "--gpu-memory-utilization", {"think":".52","llama":".96"}.get(a.verifier,".38"),
               "--enable-prefix-caching" if a.v_apc else "--no-enable-prefix-caching"]
        if a.verifier == "orm":
            cmd += ["--runner", "pooling", "--convert", "classify",
                    "--pooler-config", json.dumps({"seq_pooling_type": "LAST", "use_activation": False})]
        elif a.verifier == "think":
            cmd += ["--runner", "generate", "--generation-config", "vllm",
                    "--max-logprobs", "20", "--enable-prompt-tokens-details"]
        else:
            p = Path(__file__).resolve().parent / "native_plugin"
            extra = os.environ.get("PYTHONPATH", "")
            cmd = ["env", f"PYTHONPATH={p}{os.pathsep}{extra}" if extra else f"PYTHONPATH={p}",
                   "VLLM_PLUGINS=pdv_llama", *cmd, "--runner", "pooling",
                   "--hf-overrides", '{"architectures":["LlemmaStepReward"]}',
                   "--pooler-config", '{"tok_pooling_type":"STEP","step_tag_id":8094}']
        if a.v_enforce_eager:
            cmd += ["--enforce-eager"]
    if a.jit_monitor_verbose and role!="v":
        cmd+=["--jit-monitor-verbose"]
    if role=="v" and a.v_scheduling_policy=="priority":
        cmd+=["--scheduling-policy","priority"]
    if a.decode_seqs and role in ("d","agg"):
        cmd[cmd.index("--max-num-seqs")+1]=str(a.decode_seqs)
    return cmd


original = native.command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("gpus", "layout"):
        p.add_argument("--"+opt, required=True)
    for opt in ("model", "prm", "out"):
        p.add_argument("--"+opt, required=True, type=Path)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--profile-role", choices=("p", "d", "v", "agg"))
    p.add_argument("--verifier", choices=("prm", "orm", "think", "llama"), default="prm")
    p.add_argument("--v-scheduling-policy",choices=("fcfs","priority"),default="fcfs")
    p.add_argument("--decode-seqs",type=int,default=0,
                   help="Override the sequence cap only on workers that execute generator decode.")
    for name, value in dict(context=16384, gen_batch=4096, gen_seqs=64, gen_kv=18,
                            v_context=4096, v_batch=4096, v_seqs=64, v_kv=8,
                            block=128, step_tag=151651, timeout=380).items():
        p.add_argument("--"+name.replace("_","-"), type=int, default=value)
    for flag in ("v-apc", "v-enforce-eager", "gen-eager", "no-gen-apc", "trust-config", "compact-grammar",
                 "jit-monitor-verbose","batch-invariant"):
        p.add_argument("--"+flag, action="store_true")
    a = p.parse_args()
    if a.decode_seqs<0:
        p.error("Use a nonnegative decode sequence cap.")
    if a.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"]="1"
    native.command = verifier_command

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        native.launch(a)
    except KeyboardInterrupt:
        print("CLOSED_OWNED_NATIVE_SERVERS", flush=True)


if __name__ == "__main__":
    main()
