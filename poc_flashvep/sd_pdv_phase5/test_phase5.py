"""Check group ownership and the pinned Draft queue boundary without GPUs."""

from queue import Queue
import json
from pathlib import Path
import socket
import sys
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from .actor_pipeline import Outstanding
from .native_tp import put_flag,topology
from .peer_control import layout,packed_cpu_reply,views
from .ready_wait import wait_reply_or_native
from .review import arrival_quartile_metrics
from .shared_actor import collect_batch, patched_proposer, pinned_implementation
from .serve import drop_prefill_spec_metrics,parse,wait_for_tp_release


class Topology(TestCase):
    def test_tp_times_dp(self):
        self.assertEqual(topology("agg_tp2",list("4567")),
                         [("agg",("4","5")),("agg",("6","7"))])

    def test_native_pd_tp(self):
        self.assertEqual(topology("pd_tp2",list("0123")),
                         [("p",("0","1")),("d",("2","3"))])

    def test_native_heterogeneous_pd_tp(self):
        self.assertEqual(topology("pd_p_tp2",list("012")),
                         [("p",("0","1")),("d",("2",))])
        self.assertEqual(topology("pd_dv_tp2",list("012")),
                         [("p",("0",)),("d",("1","2"))])
        with self.assertRaises(ValueError):
            topology("pd_dv_tp2",list("0123"))

    def test_invalid_complete_group(self):
        for ids in (list("012"),list("01234"),list("0122")):
            with self.assertRaises(ValueError):
                topology("agg_tp2",ids)

    def test_release_wait_never_stops_unknown_process(self):
        def occupied(_):
            raise RuntimeError("Unknown device owner")
        with self.assertRaisesRegex(RuntimeError,"Unknown"):
            wait_for_tp_release(["0","1"],occupied,timeout=0)

    def test_worker_override_preserves_one_flag(self):
        cmd=["--worker-cls","native_trace"]
        put_flag(cmd,"--worker-cls","tp")
        put_flag(cmd,"--worker-cls","profiled_external")
        self.assertEqual(cmd,["--worker-cls","profiled_external"])
        with self.assertRaisesRegex(ValueError,"exactly one"):
            put_flag(cmd+cmd,"--worker-cls","not_applied")

    def test_prefill_only_does_not_request_speculative_metrics(self):
        cmd=["--per-request-spec-decode-metrics","detailed","--other","value"]
        prefill={"role":"p","cmd":cmd.copy()}
        verify={"role":"d","cmd":cmd+["--speculative-config","{}"]}
        drop_prefill_spec_metrics(prefill)
        drop_prefill_spec_metrics(verify)
        self.assertEqual(prefill["cmd"],["--other","value"])
        self.assertEqual(verify["cmd"][:2],cmd[:2])

    def test_native_control_does_not_consume_request_count(self):
        command=["phase5","--gpus","0,1","--method","dflash","--layouts","agg",
                 "--port","10080","--out","/tmp/p5_parse_only","--pools","/tmp",
                 "--workloads","w4:2.5","--n","64"]
        with (patch.object(sys,"argv",command),
              patch.object(Path,"read_text",return_value=json.dumps({"rows":[{}]*80}))):
            args=parse()
        self.assertEqual(args.n,64)
        self.assertFalse(args.native_nccl_only)


class Collection(TestCase):
    def test_fifo_does_not_take_another_target(self):
        q = Queue()
        first = (("propose",0),None,monotonic())
        other = (("propose",1),None,monotonic())
        q.put(other)
        a = SimpleNamespace(policy="fifo")
        self.assertEqual(collect_batch(first,q,[],None,a),[first])
        self.assertEqual(q.get_nowait(),other)

    def test_opportunistic_merge_retains_control_and_same_lane(self):
        q = Queue()
        backlog = []
        first = (("propose",0),None,monotonic())
        q.put((("trace",0),None,monotonic()))
        q.put((("propose",0),None,monotonic()))
        other = (("propose",1),None,monotonic())
        q.put(other)
        a = SimpleNamespace(policy="opportunistic",merge_us=0,lanes=2)
        self.assertEqual(collect_batch(first,q,backlog,None,a),[first,other])
        self.assertEqual([x[0][0] for x in backlog],["trace","propose"])

    def test_bounded_wait_uses_one_clock_read_per_deadline_decision(self):
        q=Queue()
        first=(("propose",0),None,0.)
        other=(("propose",1),None,.000240)
        q.put(other)
        a=SimpleNamespace(policy="bounded",merge_us=250,lanes=2)
        actor=SimpleNamespace(last_seen={})
        with patch(__package__+".shared_actor.monotonic",side_effect=[.000249,.000251]) as now:
            self.assertEqual(collect_batch(first,q,[],actor,a),[first,other])
        self.assertEqual(now.call_count,1)

    def test_pinned_implementation_seams(self):
        self.assertTrue(callable(pinned_implementation()))
        for enabled in (False,True):
            self.assertTrue(callable(patched_proposer(enabled)))
        self.assertIn("cpu",packed_cpu_reply().__code__.co_consts)


class State(TestCase):
    def test_two_batches_and_no_stale_reply(self):
        state=Outstanding()
        state.add(("a","b"),1)
        with self.assertRaisesRegex(RuntimeError,"Duplicate"):
            state.add(("a",),2)
        state.add(("c",),3)
        with self.assertRaisesRegex(RuntimeError,"excess"):
            state.add(("d",),4)
        with self.assertRaisesRegex(RuntimeError,"does not match"):
            state.done(("a",))
        self.assertEqual(state.done(("b","a")),1)
        self.assertEqual(state.ids,{"c"})

    def test_typed_peer_views_preserve_strided_values(self):
        source={"ids":torch.arange(9,dtype=torch.int64)[::2],
                "kv":torch.arange(6,dtype=torch.int32).view(2,3).t()}
        header,extent=layout(source)
        raw=torch.empty(extent,dtype=torch.uint8)
        restored=views(raw,header,extent)
        for key,tensor in source.items():
            restored[key].copy_(tensor)
            self.assertTrue(torch.equal(restored[key],tensor))
        with self.assertRaisesRegex(ValueError,"size"):
            views(raw,header,extent+1)

    def test_ready_wakeup_leaves_datagram_for_scheduler(self):
        sender,receiver=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
        with sender,receiver:
            jobs=Outstanding()
            jobs.add(("r",),1)
            state=SimpleNamespace(ready_sock=receiver,outstanding=jobs,
                                  idle_wait_s=0.,idle_wakeups=0)
            sender.send(b"ready")
            wait_reply_or_native(state)
            self.assertEqual(state.idle_wakeups,1)
            self.assertEqual(receiver.recv(32),b"ready")


class Sustained(TestCase):
    def test_completion_rate_uses_wall_bins_not_offered_group_or_drain(self):
        done=(3.,1.5,2.5,4.5,8.,5.5,6.5,7.5)
        rows=[dict(scheduled=float(i),done=t) for i,t in enumerate(done)]
        failures=[[],["tpot"],[],["ttft"],[],["ttft"],[],[]]
        summary=dict(offered=2,completed=2,slo_count=1,ttft_ms={"p95":1},tpot_ms={"p95":2})
        with patch(__package__+".review.summarize",return_value=summary):
            result=arrival_quartile_metrics(rows,failures)
        self.assertEqual([x["good_completions_during_bin"] for x in result],[0,2,0,1])
        self.assertEqual([x["goodput_during_arrivals"] for x in result],[0.,1.,0.,1.])
