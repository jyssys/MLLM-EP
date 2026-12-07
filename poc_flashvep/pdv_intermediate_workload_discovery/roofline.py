"""Model phase FLOP/byte from the pinned dense model shapes, not wall latency."""

import argparse
import gzip
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha


def dimensions(path):
    data=json.loads(path.read_text())
    h=data["hidden_size"]
    dim=data.get("head_dim",h//data["num_attention_heads"])
    q=dim*data["num_attention_heads"]
    kv=dim*data["num_key_value_heads"]
    # Q/K/V and output projection, plus the three projections in gated FFN.
    layers=data["num_hidden_layers"]
    weights=layers*(2*h*q+2*h*kv+3*h*data["intermediate_size"])
    return dict(h=h,q=q,kv=kv,layers=layers,weights=weights,vocab=data["vocab_size"],
                config_sha256=sha(path),model_revision=path.parent.name,bytes_per_element=2)


def operation(model,lengths,phase, *, outputs=1):
    """Idealized traffic with one weight read per scheduled forward."""
    b=len(lengths)
    inp=sum(lengths)
    h,kv,q,l,w,n=(model[k] for k in ("h","kv","q","layers","weights","vocab"))
    if phase in ("P","V_SCORE","V_PREFILL"):
        tokens=inp
        pairs=sum(t*(t+1)//2 for t in lengths)
        read=2*w
        kv_traffic=4*kv*l*inp
        logits=b if phase!="V_SCORE" else 0
    elif phase in ("D","V_DECODE"):
        tokens=b*outputs
        pairs=outputs*inp+b*outputs*(outputs-1)//2
        read=2*w*outputs
        kv_traffic=4*kv*l*(pairs+tokens)
        logits=tokens
    else:
        raise ValueError("Distinguish score forward from autoregressive verifier decode.")
    flops=2*w*tokens+4*q*l*pairs+2*h*n*logits
    # Model streaming reads of BF16 weights and KV plus one input/output
    # activation read/write per layer. Actual L2 reuse, FlashAttention, cache
    # layout and intermediate traffic are not measured by this estimator.
    hbm=read+kv_traffic+4*h*l*tokens+(2*h*n*max(1,logits//b) if logits else 0)
    return dict(phase=phase,batch=b,min_context=min(lengths),max_context=max(lengths),outputs=outputs,
                modeled_flops=flops,modeled_bytes=hbm,modeled_flops_per_byte=flops/hbm,
                modeled_dense_roofline_ridge=989.5/3.35,flops_components=dict(
                    linear=2*w*tokens,attention=4*q*l*pairs,lm_head=2*h*n*logits),
                byte_components=dict(layer_weights=read,kv=kv_traffic,activation=4*h*l*tokens),
                evidence="STRUCTURAL_MODEL_NOT_MEASURED_HBM_OR_FLOPS")


def historical(p):
    with gzip.open(p,"rt") as f:
        q=json.load(f)
    return dict(source=str(p),sha256=sha(p),pair=q["pair"],evidence=q["evidence"],limits=q["limits"],
                closed_waves=[{k:v for k,v in r.items() if k!="raw"} for r in q["isolated"]],
                shared_envelopes=[{k:v for k,v in t.items() if k not in ("rows","metrics_before","metrics_after")}
                                  for t in q["envelopes"]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,action="append",required=True)
    p.add_argument("--historical",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=[]
    for path in a.model:
        m=dimensions(path/"config.json")
        prefix=path.parent.parent.name
        phases=("P","D") if "Qwen3" in prefix else ("V_SCORE",) if "Math-PRM" in prefix else (
            "V_PREFILL","V_DECODE")
        grid=[operation(m,[n]*b,stage,outputs=32 if stage in ("D","V_DECODE") else 1)
              for stage in phases for b in (1,2,4,8,16,32,64,128) for n in (128,512,1024,2048)]
        out.append(dict(model=prefix,dimensions=m,curves=grid))
    save(a.out,dict(arithmetic_intensity=out,closed_wave_evidence=[historical(x) for x in a.historical],
                    hardware_reference="https://resources.nvidia.com/en-us-gpu/h100-datasheet-24306",
                    caveat="Dense BF16 peak uses half of the sparse datasheet number. Ridge line and "
                           "modeled traffic are not measurements. The closed batches are historical Native RPC data."))


if __name__=="__main__":
    main()
