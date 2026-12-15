"""Audit CUDA peer-copy records for a Native P/DV NIXL READ."""

import argparse
from bisect import bisect_left, bisect_right
from pathlib import Path
import sqlite3

from ..sd_pdv_phase6.account import Trace, qualified_cohort
from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase8.intervals import duration, union
from .nsight_peer import select


def audit(sql, folder):
    prefill, decode = read(folder/"plan.json")["servers"]
    assert prefill["gpu"] != decode["gpu"]
    meta=read(folder/f"gpu{decode['gpu']}.ranges.json")
    (ns0,host0),(ns1,host1)=meta["clock_start"],meta["clock_end"]
    assert ns1>ns0 and not meta["status"] and meta["clock_error_ns"]<=500000
    ratio=(host1-host0)/(ns1-ns0)
    def translate(x):
        return host0+round((x-ns0)*ratio)
    with sqlite3.connect(sql.resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        strings={r["id"]:r["value"] for r in select(db,"StringIds",("id","value"))}
        pids=set()
        for r in select(db,"NVTX_EVENTS",("start","text","textId","globalTid")):
            label=r["text"] or strings.get(r["textId"],"")
            if label.startswith(f"SDUM_CLOCK {decode['gpu']} ") and r["start"] in {ns0,ns1}:
                pids.add(r["globalTid"]>>24)
        pid,=pids
        peer=[]
        fields=("copyKind","start","end","bytes","globalPid","srcDeviceId","dstDeviceId","deviceId")
        for r in select(db,"CUPTI_ACTIVITY_KIND_MEMCPY",fields):
            if r["globalPid"] is None or r["globalPid"]>>24!=pid or not ns0<=r["start"]<r["end"]<=ns1:
                continue
            # These are CUDA record ordinals in the DV process, not nvidia-smi indices.
            if r["copyKind"]==10 and r["srcDeviceId"]==1 and r["dstDeviceId"]==r["deviceId"]==0:
                peer.append((translate(r["start"]),translate(r["end"]),r["bytes"]))
    peer.sort()
    starts=[x[0] for x in peer]
    part,=folder.glob("0*_1.json")
    cohort, observer=qualified_cohort(folder,part)
    trace=Trace.read(folder)
    margin=round(meta["clock_error_ns"])+50000
    probes={}
    all_windows=[]
    for req,kinds in trace.requests.items():
        post, raw, poll=(kinds.get(key,[]) for key in ("kv_post","kv_raw","kv_device_poll_ready"))
        if len(post)==len(raw)==len(poll)==1 and post[0]["handle"]==raw[0]["handle"]:
            left,right=post[0]["t"]-margin,poll[0]["t"]+margin
            probes[req]=(left,right,raw[0])
            all_windows.append((left,right,req))
    overlapping=set()
    closed=0
    previous=None
    for left,right,req in sorted(all_windows):
        if left<closed:
            overlapping.update((previous,req))
        if right>closed:
            closed=right
            previous=req
    rows=[]
    for ordinal,r in enumerate(cohort["rows"]):
        req=trace.alias(r.get("emitter_id"))
        if req not in probes or req in overlapping or r["status"]!="OK":
            continue
        left,right,raw=probes[req]
        found=peer[bisect_left(starts,left):bisect_right(starts,right)]
        if not found or any(x[1]>right for x in found) or sum(x[2] for x in found)!=raw["bytes"]:
            continue
        rows.append(dict(ordinal=ordinal,prompt_sha256=r["prompt_sha256"],
            nixl_reported_bytes=raw["bytes"],nixl_descriptors=raw["descs"],copy_count=len(found),
            device_copy_bytes=sum(x[2] for x in found),device_copy_union_ns=duration(union((x[0],x[1]) for x in found)),
            relative_copy_ranges_ns=[(a-left,b-left) for a,b in union((x[0],x[1]) for x in found)],
            copy_anchor_host_ns=left))
    return dict(physical_pair=[prefill["gpu"],decode["gpu"]],cuda_record_pair=[1,0],
        binding="Native 1P/1DV: sole remote producer registered by the receiving NIXL worker",
        observer=observer,clock_error_ns=meta["clock_error_ns"],trace_valid=not trace.errors,
        n_offered=len(cohort["rows"]),n_exact_byte_joins=len(rows),
        captured_peers=len(peer),captured_peer_bytes=sum(x[2] for x in peer),rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sql",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    write(a.out,audit(a.sql,a.folder),compact=True)


if __name__=="__main__":
    main()
