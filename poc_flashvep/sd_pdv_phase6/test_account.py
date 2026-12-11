"""Check interval arithmetic and dependency joins."""

from unittest import TestCase

from .account import Trace, actor_spans, partition
from .compare import cluster_interval
from .device import exclusive, intervals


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
