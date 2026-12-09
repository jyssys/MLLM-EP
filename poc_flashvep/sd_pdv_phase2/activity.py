"""Read CUPTI buffers by physical device, even if several engines share it."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_motivation_discovery.analyze import read


DTYPE=[("kind","S1"),("start","i8"),("end","i8"),("extra","i8"),
       ("corr","i8"),("stream","i8"),("device","i8"),("graph","i8")]


def merge(parts):
    if not parts:
        return np.empty((0,2),dtype=np.int64)
    rows=np.concatenate(parts)
    if len(rows)==0:
        return rows
    rows=rows[np.argsort(rows[:,0],kind="stable")]
    ends=np.maximum.accumulate(rows[:,1])
    cuts=np.flatnonzero(np.r_[True,rows[1:,0]>ends[:-1]])
    return np.column_stack([rows[cuts,0],ends[np.r_[cuts[1:]-1,len(rows)-1]]])


def span(intervals):
    return int(np.diff(intervals,axis=1).sum())


def intersection_intervals(a,b):
    i,j=0,0
    result=[]
    while i<len(a) and j<len(b):
        l,r=a[i]; x,y=b[j]
        start,end=max(l,x),min(r,y)
        if end>start:
            result.append((start,end))
        if r<y:
            i+=1
        else:
            j+=1
    return np.array(result,dtype=np.int64).reshape(-1,2)


def intersects(a,b):
    return span(intersection_intervals(a,b))


def unpack(path,left,right):
    tags=read(path.with_suffix(".ranges.json"))
    mapping={int(key):value for key,value in tags["activity_device_uuid"].items()}
    dev0,host0=tags["clock_start"]
    dev1,host1=tags["clock_end"]
    factor=(host1-host0)/max(1,dev1-dev0)
    raw=np.loadtxt(path,dtype=DTYPE,delimiter=",",skiprows=1,ndmin=1)
    faults=raw[(raw["kind"]==b"Z")&((raw["start"]!=0)|(raw["end"]!=0)|(raw["extra"]!=0))]
    launched=np.sort(raw[raw["kind"]==b"E"],order=["corr","extra"])
    execs=raw[(raw["kind"]==b"K")|(raw["kind"]==b"M")|(raw["kind"]==b"X")]
    invalid=int((execs["end"]<=execs["start"]).sum())
    start=np.maximum(int(left*1e9),
                     host0+np.rint((execs["start"]-dev0)*factor).astype("i8"))
    end=np.minimum(int(right*1e9),
                   host0+np.rint((execs["end"]-dev0)*factor).astype("i8"))
    in_window=start<end
    execs,start,end=execs[in_window],start[in_window],end[in_window]
    markers=np.zeros(len(execs),dtype=np.int32)
    if len(launched):
        first=np.searchsorted(launched["corr"],execs["corr"],"left").clip(0,len(launched)-1)
        last=(np.searchsorted(launched["corr"],execs["corr"],"right")-1).clip(0,len(launched)-1)
        good=(launched["corr"][first]==execs["corr"])&(launched["extra"][first]==launched["extra"][last])
        markers[good]=launched["extra"][first[good]]
    ranges={int(row["id"]):row for row in tags["ranges"]}
    names=["UNCLASSIFIED"]
    label_by_marker=np.zeros(max(ranges,default=0)+1,dtype=np.int32)
    for marker,row in ranges.items():
        label=row["label"]
        if label=="TARGET":
            label=(row.get("shape") or {}).get("stage","UNCLASSIFIED")
        if label not in names:
            names.append(label)
        label_by_marker[marker]=names.index(label)
    labels=label_by_marker[np.where((markers>0)&(markers<len(label_by_marker)),markers,0)]
    return dict(mapping=mapping,faults=[list(x) for x in faults.tolist()],invalid=invalid,
                ranges=ranges,names=names,labels=labels,markers=markers,
                records=execs,intervals=np.column_stack((start,end)))


def timeline_segments(data,source,start_ns,end_ns):
    records,intervals=data["records"],data["intervals"]
    in_excerpt=((records["kind"]==b"K")&(intervals[:,0]<end_ns)
                &(intervals[:,1]>start_ns))
    for local,uuid in data["mapping"].items():
        device=in_excerpt&(records["device"]==local)
        for marker in np.unique(data["markers"][device]):
            keep=device&(data["markers"]==marker)
            shapes=data["ranges"].get(int(marker),{}).get("shape") or {}
            for first,last in merge([intervals[keep]]):
                yield dict(gpu=uuid,start_ns=max(int(first),start_ns)-start_ns,
                           end_ns=min(int(last),end_ns)-start_ns,
                           stage=data["names"][data["labels"][keep][0]],requests=shapes.get("req",[]),
                           range_id=int(marker),source=source)


def physical(paths,left,right,with_samples=False,focus_overlap=False):
    unions=defaultdict(lambda: defaultdict(list))
    copies=defaultdict(dict)
    graph=defaultdict(lambda:[0,0])
    errors=[]
    ids=defaultdict(set)
    peer=defaultdict(int)
    per_engine=defaultdict(list)
    segments=[]
    excerpt_ns=int(left*1e9)
    retained=[]
    for path in paths:
        x=unpack(path,left,right)
        if x["invalid"] or x["faults"]:
            errors.append(dict(path=str(path),invalid=x["invalid"],
                               faults=[list(r[1:4]) for r in x["faults"]]))
        r=x["records"]
        for endpoints in np.unique(r["graph"][r["kind"]==b"X"]):
            src,dst=(x["mapping"].get(int(endpoints)>>16),
                     x["mapping"].get(int(endpoints)&0xffff))
            if not src or not dst:
                errors.append(dict(path=str(path),unmapped_peer_endpoints=int(endpoints)))
                continue
            for code,label in enumerate(x["names"]):
                indices=(r["kind"]==b"X")&(r["graph"]==endpoints)&(x["labels"]==code)
                if indices.any():
                    peer[f"{src}>{dst}:{label}"]+=int(r["extra"][indices].sum())
        for local,uuid in x["mapping"].items():
            device=r["device"]==local
            kernels=(r["kind"]==b"K")&device
            if uuid not in unions:
                unions[uuid]
            graph[uuid][0]+=int((kernels&(r["graph"]!=0)).sum())
            graph[uuid][1]+=int((kernels&(r["graph"]!=0)&(x["labels"]!=0)).sum())
            ids[uuid].add(path.stem)
            for code,label in enumerate(x["names"]):
                use=x["labels"]==code
                ix=use&kernels
                if ix.any():
                    compact=merge([x["intervals"][ix]])
                    unions[uuid][label].append(compact)
                    per_engine[(path.stem,label)].append(compact)
                selected=r[use&device&(r["kind"]==b"M")]
                for direction in np.unique(selected["graph"]):
                    key=f"{label}:{direction}"
                    copies[uuid][key]=copies[uuid].get(key,0)+int(
                        selected["extra"][selected["graph"]==direction].sum())
        seen=set(int(x) for x in np.unique(r["device"]))
        if not seen<=set(x["mapping"]):
            errors.append(dict(path=str(path),unmapped=sorted(seen-set(x["mapping"]))))
        if with_samples:
            if focus_overlap:
                # Delay the short excerpt until we know where the two engines overlapped.
                retained.append((x,path.stem))
            else:
                segments.extend(timeline_segments(x,path.stem,excerpt_ns,excerpt_ns+350_000_000))
    device_data, by_stage={},defaultdict(list)
    for uuid,parts in unions.items():
        pairs=[]
        labels=[]
        for lab,blocks in parts.items():
            merged=merge(blocks)
            by_stage[lab].append(merged)
            bit=1<<len(labels)
            labels.append(lab)
            pairs.extend([(merged[:,0],np.full(len(merged),bit)),
                          (merged[:,1],np.full(len(merged),-bit))])
        exclusive={}
        if pairs:
            clock=np.concatenate([x[0] for x in pairs])
            delta=np.concatenate([x[1] for x in pairs])
            order=np.argsort(clock,kind="stable")
            state=np.cumsum(delta[order])[:-1]
            duration=np.diff(clock[order])
            exclusive={lab:int(duration[state==(1<<i)].sum()) for i,lab in enumerate(labels)}
            exclusive["OVERLAP"]=int(duration[(state>0)&((state&(state-1))!=0)].sum())
        device_data[uuid]=dict(active_ns=exclusive,observed_busy=sum(exclusive.values())/(right-left)/1e9,
                memcpy_bytes=copies[uuid], graph=dict(all=graph[uuid][0],attributed=graph[uuid][1]),
                engines=sorted(ids[uuid]))
    # These are overlapping device intervals, not a per-request dependency attribution.
    wall={role:merge(by_stage[role]) for role in ("P","D","V")}
    overlapping={a+b:intersects(wall[a],wall[b]) for a,b in (("P","D"),("D","V"),("P","V"))}
    # The two experimental replicas admit distinct requests. Separate process
    # attribution is sufficient to certify cross-request overlap in that case.
    engines=sorted({path.stem for path in paths})
    cross_engine=merge([
        intersection_intervals(merge(per_engine[(d,"D")]),merge(per_engine[(v,"V")]))
        for d in engines for v in engines if d!=v])
    if retained:
        if len(cross_engine):
            lo=int(cross_engine[np.argmax(cross_engine[:,1]-cross_engine[:,0]),0])
            excerpt_ns=max(excerpt_ns,min(lo-10_000_000,int(right*1e9)-350_000_000))
        for data,source in retained:
            segments.extend(timeline_segments(data,source,excerpt_ns,excerpt_ns+350_000_000))
    return dict(devices=device_data,trace_errors=errors,
                kernel_wall_overlap_ns=overlapping,short_actual_timeline=segments,
                excerpt_offset_ns=excerpt_ns-int(left*1e9),
                peer_copy_activity_bytes=dict(peer),
                cross_engine_dv_overlap_ns=span(cross_engine))
