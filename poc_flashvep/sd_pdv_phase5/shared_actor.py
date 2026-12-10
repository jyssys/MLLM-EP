"""One Native Draft process with separately controlled batch collection."""

import argparse
import inspect
import json
from pathlib import Path
from queue import Empty
from time import monotonic

from ..sd_pdv_phase4 import shared_draft as base
from .peer_control import read_control


def collect_batch(first, entries, backlog, actor, a):
    waiting = [first]
    if a.policy == "fifo":
        return waiting
    deadline = first[2]+a.merge_us*1e-6
    lane = first[0][1]
    can_wait = a.policy == "bounded" or (a.policy == "adaptive" and any(
        peer != lane and first[2]-when < .025 for peer,when in actor.last_seen.items()))
    seen = {lane}
    while len(waiting) < a.lanes:
        try:
            remaining=deadline-monotonic()
            if can_wait and remaining>0:
                item = entries.get(timeout=remaining)
            else:
                item = entries.get_nowait()
        except Empty:
            break
        msg = item[0]
        if msg[0] != "propose" or msg[1] in seen:
            backlog.append(item)
        else:
            seen.add(msg[1])
            waiting.append(item)
    return waiting


def pinned_implementation():
    source = inspect.getsource(base.serve)
    start = "                    deadline = monotonic() + a.merge_us*1e-6\n"
    end = "                    outputs=actor.propose("
    if source.count(start) != 1 or source.count(end) != 1:
        raise RuntimeError("The pinned Phase IV actor collection boundary changed.")
    begin, finish = source.index(start), source.index(end)
    if begin >= finish:
        raise RuntimeError("Unexpected actor collection order.")
    changed = source[:begin] + (
        "                    waiting = collect_batch(waiting[0],entries,backlog,actor,a)\n"
    ) + source[finish:]
    ready_branch='                        if msg==("stats",):\n'
    if changed.count(ready_branch)!=1:
        raise RuntimeError("The pinned private control boundary changed.")
    changed=changed.replace(ready_branch,
        '                        if (len(msg)==3 and msg[:2]==("trace_control",0)\n'
        '                                and msg[2] in ("start","mark_end","flush")):\n'
        '                            reply=Queue(maxsize=1)\n'
        '                            entries.put((("trace",0,msg[2]),reply,monotonic()))\n'
        '                            conn.send(reply.get(timeout=90))\n'
        '                            return\n'+ready_branch)
    scope = vars(base) | {"Actor":AccountedActor,"collect_batch":collect_batch}
    exec(compile(changed,"<phase5-actor-collection>","exec"),scope)
    return scope["serve"]


def patched_proposer(single_view):
    source = inspect.getsource(base.Actor.propose)
    old = 'combine = lambda k: torch.cat([f[k] for f in frames], dim=1 if k=="next" else 0)'
    new = '''combine = lambda k: (frames[0][k] if len(frames)==1 else
                              torch.cat([f[k] for f in frames],dim=1 if k=="next" else 0))'''
    if source.count(old) != 1:
        raise RuntimeError("The pinned Native request merge changed.")
    anchor='                elif kind=="packed":\n'
    if source.count(anchor)!=1:
        raise RuntimeError("The pinned Draft control decoder changed.")
    source=source.replace(anchor,'                elif kind=="packed_peer":\n'
                                  '                    f.update(read_control(self,lane,value,size))\n'
                                  +anchor)
    if single_view:
        source=source.replace(old,new)
    from textwrap import dedent
    scope = vars(base) | {"read_control":read_control}
    exec(compile(dedent(source),"<phase5-actor-propose>","exec"),scope)
    return scope["propose"]


class AccountedActor(base.Actor):
    def __init__(self, a):
        super().__init__(a)
        self.last_seen = {}
        self.merged_rows = 0
        self.histogram = {}
        self.graph_forwards = 0
        self.counts_graph_replay = False
        self._propose = patched_proposer(a.single_view)
        self._stream = a.telemetry.open("x",buffering=256*1024) if a.telemetry else None

    def allocate(self,count,width):
        super().allocate(count,width)
        manager=getattr(self.draft,"query_cudagraph_manager",None)
        if self._stream and self.a.method=="dflash" and manager is not None:
            replay=manager.run_fullgraph

            def run_graph(descriptor):
                result=replay(descriptor)
                self.graph_forwards+=1
                return result

            manager.run_fullgraph=run_graph
            self.counts_graph_replay=True

    def propose(self, messages, ready_times):
        begin = monotonic()
        lanes = [m[1] for m in messages]
        counts = [len(m[3]) for m in messages]
        rows = sum(counts)
        self.last_seen.update(zip(lanes,ready_times,strict=True))
        self.merged_rows += rows if len(lanes)>1 else 0
        self.histogram[rows] = self.histogram.get(rows,0)+1
        marshal, launch, encode = self.host_marshal_s,self.host_submit_s,self.host_result_s
        cpu,peer,reply=self.total_payload_bytes,self.peer_bytes,self.result_payload_bytes
        graphs=self.graph_forwards
        features=sum(size for msg in messages for key,(_,_,size) in msg[-1].items()
                     if key.startswith("aux") or key=="last_hidden_states")
        outputs = self._propose(self,messages,ready_times)
        if self._stream:
            self._stream.write(json.dumps(dict(
                t=begin,lanes=lanes,counts=counts,rounds=[m[2] for m in messages],
                queue_ms=[(begin-r)*1000 for r in ready_times],
                marshal_ms=(self.host_marshal_s-marshal)*1000,
                submit_ms=(self.host_submit_s-launch)*1000,
                feature_bytes=features,cpu_payload_bytes=self.total_payload_bytes-cpu,
                peer_payload_bytes=self.peer_bytes-peer,reply_bytes=self.result_payload_bytes-reply,
                full_graph_forwards=self.graph_forwards-graphs if self.counts_graph_replay else None,
                encode_ms=(self.host_result_s-encode)*1000),separators=(",",":"))+"\n")
        return outputs

    def stats(self):
        if self._stream:
            self._stream.flush()
        return super().stats() | dict(
            policy=self.a.policy,merge_window_us=self.a.merge_us,
            merged_rows=self.merged_rows,batch_rows_histogram=self.histogram,
            full_graph_forwards=self.graph_forwards if self.counts_graph_replay else None,
            single_frame_no_concat=self.a.single_view)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("socket","rendezvous"):
        p.add_argument("--"+field,required=True)
    p.add_argument("--method",choices=("dflash","eagle3"),required=True)
    p.add_argument("--draft-graph",choices=("NONE","FULL_DECODE_ONLY"),required=True)
    for field in ("k","context","batch","seqs","lanes","merge-us"):
        p.add_argument("--"+field,type=int,required=True)
    p.add_argument("--policy",choices=("fifo","opportunistic","bounded","adaptive"),required=True)
    p.add_argument("--single-view",action="store_true")
    p.add_argument("--telemetry",type=Path)
    a = p.parse_args()
    if not 1 <= a.lanes <= 7 or not 0 <= a.merge_us <= 1000:
        p.error("Use a registered lane count and collection window.")
    pinned_implementation()(a)


if __name__ == "__main__":
    main()
