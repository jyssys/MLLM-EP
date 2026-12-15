"""Audit Nsight copy endpoints by CUDA correlation and packed-frame NVTX ranges."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
import re
import sqlite3
import subprocess

from ..sd_pdv_phase7.common import write


def select(db, table, required):
    fields={r[1] for r in db.execute(f"PRAGMA table_info({table})")}
    if not set(required)<=fields:
        return []
    return db.execute(f"SELECT * FROM {table}")


def reduce(sql):
    spans=defaultdict(list)
    counts=Counter()
    with sqlite3.connect(f"{sql.as_uri()}?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        strings={r["id"]:r["value"] for r in select(db,"StringIds",("id","value"))}
        for r in select(db,"NVTX_EVENTS",("start","end","globalTid")):
            label=(r["text"] if "text" in r.keys() else None) or (
                   strings.get(r["textId"],"") if "textId" in r.keys() else "")
            parsed=re.fullmatch(r"SDUM:(UM_(?:VD_COPY|DV_COPY|PACK|EMBED_LOOKUP|EMBED_STAGE)):(\d+):(\d+)",label or "")
            if parsed and r["end"] is not None:
                spans[r["globalTid"]].append((r["start"],r["end"],parsed[1],int(parsed[2]),int(parsed[3])))
                counts["nvtx_"+parsed[1]]+=1
        ordered={tid:(sorted(v),sorted(x[0] for x in v)) for tid,v in spans.items()}
        api=defaultdict(set)
        wait_spans=defaultdict(list)
        packet_waits=Counter()
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
            for row in select(db,table,("start","globalTid","correlationId")):
                val,starts=ordered.get(row["globalTid"],((),()))
                i=bisect_right(starts,row["start"])-1
                if i>=0 and row["start"]<val[i][1]:
                    api[row["correlationId"]].add(val[i][2:])
                if table=="CUPTI_ACTIVITY_KIND_RUNTIME" and "nameId" in row.keys() and "end" in row.keys():
                    name=strings.get(row["nameId"],"")
                    if name.startswith(("cudaStreamWaitEvent","cudaEventSynchronize")):
                        tag=val[i][2] if i>=0 and row["start"]<val[i][1] else "outside_packet"
                        wait_spans[tag,name].append(row["end"]-row["start"])
                        if name.startswith("cudaStreamWaitEvent") and tag in {"UM_VD_COPY","UM_DV_COPY"}:
                            packet_waits[f"{val[i][3]}:{tag}"]+=1
        measured=[]
        table_schema={}
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            if not name.startswith("CUPTI_ACTIVITY_KIND_MEMCPY"):
                continue
            schema=[r[1] for r in db.execute(f"PRAGMA table_info({name})")]
            table_schema[name]=schema
            for r in select(db,name,("start","end","correlationId","bytes")):
                counts["raw_"+name]+=1
                keys=api.get(r["correlationId"],())
                if len(keys)!=1:
                    continue
                label,step,expected=next(iter(keys))
                counts["correlated_"+label]+=1
                if label not in {"UM_VD_COPY","UM_DV_COPY"}:
                    continue
                src=r["srcDeviceId"] if "srcDeviceId" in schema else None
                dst=r["dstDeviceId"] if "dstDeviceId" in schema else None
                if src is None or dst is None or int(src)==int(dst) or min(src,dst)<0:
                    counts["unresolved_endpoints"]+=1
                    continue
                if r["bytes"]<=0 or r["bytes"]>expected or r["end"]<=r["start"]:
                    counts["payload_or_timestamp_mismatch"]+=1
                    continue
                measured.append(dict(direction=label,step=step,source_device=src,dest_device=dst,
                                     bytes=r["bytes"],packed_frame_bytes=expected,
                                     start_ns=r["start"],end_ns=r["end"],
                                     cuda_correlation=r["correlationId"]))
    # A separate collector run must not be inserted into a matched per-request table.
    waits=[dict(scope=k,api=api_name,n=len(ts),mean_api_us=sum(ts)/len(ts)/1e3)
           for (k,api_name),ts in wait_spans.items()]
    return dict(counts=dict(counts),copy_schema=table_schema,events=measured,cuda_wait_api=waits,
        packet_wait_submissions=dict(packet_waits),
        status="DIAGNOSTIC_RESOLVED_ENDPOINTS" if measured else "UNMEASURED_NO_JOINED_ENDPOINTS",
        scope="Separate Nsight observer, not the main matched-request physical captures.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sqlite",type=Path,required=True)
    a=p.parse_args()
    if not a.sqlite.is_file():
        subprocess.run(["nsys","export","--type=sqlite",f"--output={a.sqlite}",str(a.source)],check=True)
    write(a.out,reduce(a.sqlite.resolve()),compact=True)


if __name__=="__main__":
    main()
