"""Generate public held-out design descriptors without opening answer traces."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import optimizer
from .cohorts import load_rows
from .demand import Workload
from .matrix import FOUR, SCALE, THREE
from .placement import Placement
from .plans import TWO


ANCHORS={
    2:list(TWO.values()),
    3:[THREE[x] for x in ("agg3","hybrid_2g1v","hybrid_1g2v","full_1p1d1v","partial_1p2dv")],
    4:[FOUR[x] for x in ("agg4","hybrid_3g1v","hybrid_2g2v","full_1p2d1v","full_1p1d2v","partial_2pv2d")],
    6:[SCALE[6][x] for x in ("agg6","hybrid_4g2v","hybrid_3g3v","full_2p2d2v")],
    8:[SCALE[8][x] for x in ("agg8","hybrid_6g2v","hybrid_5g3v","full_2p4d2v")],
}

# Separate physical scopes can serve concurrently on the same host. Keep
# their Native HTTP and NIXL listener blocks disjoint from the high-port
# calibration suites. A case uses stride 160 and the side channel at +100.
PORTS={"m1_2":(6000,6880),"m3_2":(7700,8580),"m2_2":(2500,3300),"m4_2":(4100,4900),
       "3":(9500,10950),"4":(12500,14750),"6":(17030,18000),"8":(17030,18000)}


def manifest_size(name):
    if "_load" in name:
        return int(name.rsplit("_load",1)[1])
    return {"cap_extended_final":384,"cap_extended_confirm":256,"cap_math500_new":84}.get(name,0)


def cell(name,pair,*,gpu_ids,qps,count,deadline,algorithm="beam",width=4,interval=1,
         repeats=1,seed,level,top_k=3,arrival="poisson",bon_share=0.,
         manifest=None,tuned=False):
    budget=len(gpu_ids)
    port,replay_port=PORTS[f"{pair}_2" if budget==2 else str(budget)]
    if manifest is None:
        manifest="cap_extended_final"+(f"_load{count}" if count>=512 else "")
    size=manifest_size(manifest)
    if size and size<count:
        raise ValueError("The requested start would not consume the declared load.")
    work=Workload(pair,algorithm,width,interval,8,2,qps,count,deadline,budget,
                  arrival=arrival,bon_share=bon_share,
                  configuration="best_tuned" if tuned else "controlled")
    kwargs={}
    oracle=[Placement(tuple(s.split(","))).key for s in ANCHORS[budget]]
    if pair in ("m2","m4") and budget==2:
        oracle=[k for k in oracle if not k.startswith("p/dv:")]
        kwargs["domain"]=oracle
    if pair=="m5":
        if budget!=4:
            raise ValueError("Large-verifier confirmation uses four actual GPUs.")
        oracle=[Placement(slots,1,tp).key for slots in (("pd","pd","v","v"),("p","d","v","v"))
                for tp in (1,2)]
        ref=oracle[0]
        oracle.append(Placement(("pdv",)*4,2,2).key)
        kwargs.update(tp_pairs=[[1,1],[1,2],[2,2]],domain=oracle,quality_reference=ref)
    many_warm=count>=128 or budget>=4
    return dict(name=pair+"_final_"+name,workload=asdict(work),gpus=gpu_ids,
                port=port,replay_port=replay_port,manifest=manifest,seeds=[seed+i*187 for i in range(repeats)],
                replay_seed=seed-177,top_k=top_k,replay_n=16 if pair in ("m2","m4") else 64,
                proposed_level=level,oracle=oracle,
                warm=12 if pair in ("m2","m4") else 48 if many_warm else 32,
                warm_open_loop=pair in ("m1","m3","m5") and (algorithm=="bon" or bon_share>0.),
                warm_manifest="cap_warm_load64" if many_warm else "cap_warm",**kwargs)


def design(level):
    # Frozen descriptor grid. As-calibrated changes must occur before the
    # first final trace and need a distinct receipt.
    A=[0,1]
    B=[2,3]
    L=[0,1,2]
    R=[4,5,6,7]
    common=dict(level=level)
    return [
        cell("beam_2g","m1",gpu_ids=A,qps=2.,count=128,deadline=30,repeats=3,
             seed=927161,**common),
        cell("beam_2g_tuned","m1",gpu_ids=A,qps=2.,count=128,deadline=30,tuned=True,
             seed=927161,**common),
        cell("bon_2g","m1",gpu_ids=A,qps=3.1,count=128,deadline=30,algorithm="bon",
             seed=927173,**common),
        cell("sustain_2g","m1",gpu_ids=A,qps=3.2,count=512,deadline=30,repeats=1,
             seed=927185,**common),
        cell("beam_2g","m3",gpu_ids=B,qps=2.2,count=128,deadline=60,repeats=3,
             seed=927191,**common),
        cell("bon_2g_tuned","m3",gpu_ids=B,qps=2.3,count=128,deadline=60,algorithm="bon",tuned=True,
             seed=927193,**common),
        cell("beam_g4_2g","m3",gpu_ids=B,qps=2.9,count=128,deadline=60,interval=4,
             seed=927199,**common),
        cell("sustain_2g","m3",gpu_ids=B,qps=2.6,count=512,deadline=60,
             seed=927211,**common),
        cell("sustain_3g","m1",gpu_ids=L,qps=3.7,count=1024,deadline=30,
             seed=927223,top_k=5,**common),
        cell("beam_g4_3g","m1",gpu_ids=L,qps=3.1,count=128,deadline=30,interval=4,
             seed=927229,**common),
        cell("beam_3g","m3",gpu_ids=L,qps=2.8,count=128,deadline=60,
             seed=927241,**common),
        cell("sustain_4g","m1",gpu_ids=R,qps=4.65,count=1024,deadline=30,
             seed=927257,top_k=5,**common),
        cell("mixed_4g","m1",gpu_ids=R,qps=4.1,count=512,deadline=30,arrival="bursty",bon_share=.4,
             manifest="cap_extended_confirm_load512",seed=927259,**common),
        cell("beam_g2_4g","m3",gpu_ids=R,qps=3.3,count=128,deadline=60,interval=2,
             seed=927263,**common),
        cell("beam_6g","m1",gpu_ids=[0,1,2,3,4,5],qps=5.2,count=512,deadline=30,
             seed=927287,**common),
        cell("beam_8g","m1",gpu_ids=list(range(8)),qps=6.25,count=1024,deadline=30,
             seed=927301,**common),
        cell("think_2g","m2",gpu_ids=[4,5],qps=.105,count=48,deadline=180,width=2,interval=4,
             seed=927307,**common),
        cell("think_2g","m4",gpu_ids=[6,7],qps=.096,count=48,deadline=180,width=2,interval=4,
             seed=927319,**common),
        cell("large_v_4g","m5",gpu_ids=R,qps=3.25,count=128,deadline=60,width=2,
             seed=927353,**common),
        cell("math500_2g","m1",gpu_ids=A,qps=2.2,count=84,deadline=30,
             manifest="cap_math500_new",seed=927377,**common),
        cell("aime26_2g","m3",gpu_ids=B,qps=1.35,count=128,deadline=60,
             manifest="aime26_hold_load128",seed=927389,**common),
        # Include independently held-out finite-qualified operating points,
        # not only the intentional overload controls above.
        cell("boundary_2g","m1",gpu_ids=A,qps=2.15,count=512,deadline=30,
             manifest="cap_extended_confirm_load512",seed=927409,**common),
        cell("boundary_2g","m3",gpu_ids=B,qps=1.85,count=512,deadline=60,
             manifest="cap_extended_confirm_load512",seed=927421,**common),
        cell("unseen_width6_2g","m1",gpu_ids=A,qps=1.65,count=128,deadline=30,width=6,
             manifest="cap_extended_confirm",seed=927433,**common),
        cell("interactive_3g","m1",gpu_ids=L,qps=2.5,count=128,deadline=30,repeats=3,
             manifest="cap_extended_confirm",seed=927443,**common),
        cell("pressure_4g","m1",gpu_ids=R,qps=5.30,count=1024,deadline=30,repeats=3,
             manifest="cap_extended_confirm_load1024",seed=927457,top_k=5,**common),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--proposed-level",type=int,default=6)
    p.add_argument("--warm-source",type=Path)
    p.add_argument("--only",action="append",default=[])
    a=p.parse_args()
    if a.warm_source:
        d=json.loads(a.warm_source.read_text())
        d.update(source_cohort=optimizer.sha(a.warm_source),source_questions=len(d["rows"]),
                 rows=load_rows(d["rows"],64,912611))
        optimizer.save(a.out,d)
        return
    cells=design(a.proposed_level)
    for x in cells:
        if not a.only or x["name"] in a.only:
            optimizer.save(a.out/(x["name"]+".json"),x)
    if a.only and not set(a.only)<={x["name"] for x in cells}:
        p.error("At least one requested cell is not in the design.")


if __name__=="__main__":
    main()
