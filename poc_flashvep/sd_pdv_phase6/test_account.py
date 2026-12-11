"""Check interval arithmetic and dependency joins."""

from unittest import TestCase

from .account import Trace, actor_spans, pack_execution_overlap, partition, partition_segments, select_partition
from .compare import cluster_interval, tail_groups
from .device import exclusive, intervals
from .review import component_rows


class SpanTest(TestCase):
    def test_partition_measures_each_instant_once(self):
        spans=[(0,10,"host",1),(2,4,"kv",2),(3,5,"kernel",2)]
        self.assertEqual(partition(-2,12,spans),
                         {"unattributed":4,"host":7,"kv":1,"overlap_unresolved":1,"kernel":1})

    def test_protocol_requires_exact_lanes_rounds_and_batch_ids(self):
        trace=Trace()
        key=(1,2)
        trace.calls[key]=dict(t=0,end=15,b=12,gpu=1)
        trace.tx[key]=dict(t=1,ids=["request"],prefill=[False])
        trace.rx[key]=dict(t=14,reply_bytes=16)
        trace.actors[key]=(dict(t=4,ready=[2],ids=[["request"]],submit=5,submitted=7,
                                encode=[[8,10]],end=13),0,2)
        value=actor_spans(trace,key)
        self.assertEqual(partition(0,15,value["spans"])["draft_actor_queue"],2)
        self.assertEqual(partition(0,15,value["spans"])["d_to_v_reply_protocol"],1)
        trace.rx[key]["t"]=12
        self.assertIsNone(actor_spans(trace,key))

    def test_requests_in_the_same_prompt_cluster_do_not_create_an_interval(self):
        self.assertIsNone(cluster_interval([1.,3.],["prompt1","prompt1"]))
        self.assertEqual(cluster_interval([2.,2.,2.],["a","b","c"],draws=20),[2.,2.])

    def test_physical_gpu_labels_exclude_double_counting(self):
        self.assertEqual(exclusive({"P":[intervals([(1,5)])],"V":[intervals([(4,7)])]}),
                         {"P":3,"V":2,"OVERLAP":1})

    def test_pack_device_overlap_does_not_count_as_copy_time(self):
        self.assertEqual(pack_execution_overlap([(10,24,"copy_call",3)],
                         [(2,17,"verify_kernel",6),(22,26,"prefill_kernel",6)]),
                         {"blocking_host_interval_ns":14,
                          "device_overlap_ns":{"verify_kernel":7,"unattributed":5,"prefill_kernel":2}})

    def test_cached_segments_match_direct_splits(self):
        spans=[(0,10,"host",1),(2,4,"kv",2),(3,5,"kernel",2),(11,14,"queue",2)]
        parts=partition_segments(-2,16,spans)
        ends=[b for a,b,k in parts]
        for lo in range(-2,16):
            for hi in range(lo,17):
                self.assertEqual(select_partition(lo,hi,parts,ends),partition(lo,hi,spans))

    def test_component_means_include_zero_contributions(self):
        values=list(component_rows({},"e2e",[{"kv":1000000,"other":1000000},{"other":2000000}]))
        by_name={r["component"]:r for r in values}
        self.assertEqual(by_name["kv"]["nonzero"],1)
        self.assertEqual(by_name["kv"]["mean_ms"],.5)
        self.assertEqual(by_name["full_interval"]["fraction_of_pooled_interval"],1.)

    def test_tail_groups_do_not_treat_one_token_as_zero_tpot(self):
        single=dict(e2e_ns=1000000,tpot_ms=None,p95_burst_ms=None,slo_failures=[],
                    e2e={"delivery":1000000},largest_burst_ns={})
        long=dict(e2e_ns=2000000,tpot_ms=2.,p95_burst_ms=2.,slo_failures=["burst"],
                  e2e={"wait":2000000},largest_burst_ns={"wait":1000000})
        groups={r["group"]:r for r in tail_groups([single,long])}
        self.assertEqual(groups["slo_pass"]["tpot_ms"]["p50"],None)
        self.assertEqual(groups["at_or_above_tpot_p95"]["n"],1)
        self.assertEqual(groups["slo_violation"]["pooled_largest_gap_component_fraction"],{"wait":1.})
