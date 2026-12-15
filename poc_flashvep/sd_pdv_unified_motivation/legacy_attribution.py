"""Locate existing Phase VIII residuals without assigning new causes to them."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..sd_pdv_phase6.account import Trace, json_lines
from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.communication_accounting import COMMON, get_protocol, kernel_marks, position_cycles
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.accounting import (DRAFT, TARGET, VERIFY, edge_ranges, extra_activities,
                                       host_regions, linked_calls, ranges, subtract_costs)
from ..sd_pdv_phase8.intervals import duration, partition, intersect, subtract, union
from .assemble import OLD


def recheck(raw, run):
    before=read(raw/"accounted_final"/f"{run}.json")
    source=Path(before["remote"]["source"])
    if not source.is_file():
        parts=source.parts
        if "runs" in parts:
            source=raw.joinpath(*parts[parts.index("runs"):])
    folder=source.parent
    cohort=read(source)
    trace=Trace.read(folder)
    lo,hi,marks=kernel_marks(folder,cohort,set(before["remote"]["draft_device_ids"]),trace)
    proto,keyed=get_protocol(trace)
    tagged,_=extra_activities(folder,lo,hi)
    sender_waits=defaultdict(list)
    plan=folder.parent/"phase8_observer.json"
    if plan.is_file() and "--peer-control" in read(plan)["argv"]:
        for events in sorted(folder.glob("events-*.jsonl")):
            for m in json_lines(events):
                if m["e"]=="sd8_peer_sender_wait":
                    sender_waits[m["lane"],m["tick"]].append((m["t"],m["end"]))
    for old in before["pairs"]:
        ordinal=old["ordinal"]
        row=cohort["rows"][ordinal]
        req=trace.alias(row["emitter_id"])
        pref=trace.alias(row.get("p_id"))
        own=marks[req]+(marks.get(pref,[]) if pref and pref!=req else [])
        cycles=position_cycles(marks[req],proto[req],cohort["k"])
        transition=edge_ranges(cycles.values())
        calls=linked_calls(trace,keyed,req)
        host=host_regions(calls,sender_waits)
        subject=tagged.get(req,[])
        physical=union(t for x in subject for t in x["ranges"])
        encode=union((a,b) for a,b,k,_ in proto[req] if k=="actor_single_message_result_encode")
        explicit=union(host["explicit"]+intersect(encode,transition))
        normal=ranges(own,VERIFY|TARGET|DRAFT)
        *_,expanded,identified=subtract_costs(transition,ranges(marks[req],COMMON),host["initial"],
                                            explicit,physical,normal)
        residual=subtract(expanded,identified)
        reproduced=duration(expanded)/1e6
        identity=abs(reproduced-old["remote"]["dv_extended_remote_boundary_ms"])<1e-5
        identity &= abs(duration(residual)/1e6-old["remote"]["dv_unresolved_boundary_ms"])<1e-5
        locations={
            "actor_queued":union(host["actor_queue"]),
            "receiver_input_staging_window":union((a,b) for item,_ in calls for a,b,k,_ in item["spans"]
                                                    if k=="actor_input_staging"),
            "actor_materialization_window":union((a,b) for item,_ in calls for a,b,k,_ in item["spans"]
                                                   if k in {"draft_execute_or_materialize","actor_after_output_ready"}),
            "observed_sender_wait_span":union(host["blocking"]+host["initial_block"]),
        }
        views=partition(residual,list(locations.items()))
        initial=sum(1 for call,j in calls if call["tx"]["prefill"][j])
        tx_bytes,rx_bytes=0.,0.
        for item,j in calls:
            total=sum(item["tx"]["tokens"])
            members=len(item["tx"]["ids"])
            assert total and members
            tx_bytes+=item["tx"]["feature_bytes"]*item["tx"]["tokens"][j]/total
            tx_bytes+=item["tx"]["control_bytes"]/members
            rx_bytes+=item["rx"]["reply_bytes"]/members
        yield dict(run=run,ordinal=ordinal,document=old["document"],qps=cohort["qps"],method=cohort["method"],
            k=cohort["k"],input_tokens=row["input_tokens"],output_tokens=len(row["output_ids"]),
            status="HISTORICAL_MEASURED_OVERLAP_NOT_CAUSAL" if identity else "DIAGNOSTIC_REDUCER_MISMATCH",
            expanded_ms=reproduced,original_residual_ms=old["remote"]["dv_unresolved_boundary_ms"],
            reconstructed_residual_ms=duration(residual)/1e6,
            protocol_init_calls=initial,protocol_recurrent_calls=len(calls)-initial,
            logical_directional_envelopes=2*len(calls), measured_tensor_and_control_bytes=tx_bytes+rx_bytes,
            initial_KV_reported_bytes=old["kv_payload_bytes"],
            **{k+"_overlap_ms":v/1e6 for k,v in views.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-raw",type=Path,default=OLD)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    csv_write(a.out,[r for case in ("confirm_bridge_1k1024_r2","dflash_k15_32k64_initial_only_bi")
                    for r in recheck(a.old_raw,case)])


if __name__=="__main__":
    main()
