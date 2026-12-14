"""Contract tests for routing, measured headroom, and capacity brackets."""

import unittest
from json import JSONDecodeError
from pathlib import Path
from unittest.mock import patch

from .evaluation import memory_telemetry, prefill_intervals, table_capacity, tail_ci
from .events import BufferedSink
from .external_results import official_scope_status
from .routing import Router
from .selection import POLICIES, choose, points_at, qualified
from .serve import DeferredChoice
from ..sd_pdv_phase7.test_contracts import scheduled


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.plan=[dict(role="p",gpu=0,url="p0"),dict(role="p",gpu=1,url="p1"),
            dict(role="d",gpu=2,url="d2",phase11_worker_k=7),
            dict(role="d",gpu=3,url="d3",phase11_worker_k=15)]
        self.row=dict(prompt=[1]*1024,output_tokens=128,natural=False,domain="code_completion")
        first=dict(capacity_tok_s=600.,round_ms=8.,progress=1.4,tpot_tail_factor=1.15,
                   gap_p95_ms=60.,tpot_p50_ms=6.,domains={})
        second=dict(capacity_tok_s=850.,round_ms=24.,progress=1.5,tpot_tail_factor=1.3,
                    gap_p95_ms=150.,tpot_p50_ms=16.,domains={})
        self.fit=dict(by_k={"7":{"all":first,"short":first},"15":{"all":second,"short":second}})

    def test_every_prefill_to_dv_pair_is_exercised(self):
        route=Router(self.plan,"cross",{},47)
        seen={(i%2,route.choose(self.row,i)[0].gpu) for i in range(4)}
        self.assertEqual(seen,{(0,2),(0,3),(1,2),(1,3)})

    def test_incomplete_nvml_sidecar_is_not_serving_failure(self):
        incomplete=JSONDecodeError("Partial read of telemetry","{",1)
        with patch(memory_telemetry.__module__+".read",side_effect=incomplete):
            self.assertEqual(memory_telemetry(Path("device_memory.json"),[]),
                             ({},"HOLD_TELEMETRY_FILE"))

    def test_reference_matrix_distinguishes_skips_holds_and_runs(self):
        self.assertEqual(official_scope_status([{"evidence":"NOT_RUN"}]),"NOT_RUN")
        self.assertEqual(official_scope_status([{"evidence":"HOLD_ENVIRONMENT"}]),
                         "HOLD_ENVIRONMENT")
        self.assertEqual(official_scope_status([{"evidence":"REFERENCE_ONLY"}]),
                         "REFERENCE_SCOPE_ONLY")

    def test_hswa_uses_latency_when_aggregate_capacity_prefers_another_k(self):
        agg=Router(self.plan,"aggregate",self.fit,47)
        hswa=Router(self.plan,"hswa",self.fit,47)
        self.assertEqual(agg.choose(self.row,0)[0].k,15)
        w,r=hswa.choose(self.row,0)
        self.assertEqual(w.k,7)
        self.assertTrue(r["spillover_from_aggregate"])

    def test_queue_mode_does_not_use_acceptance(self):
        a=Router(self.plan,"queue",self.fit,47)
        b=Router(self.plan,"queue",{},47)
        for i in range(9):
            self.assertEqual(a.choose(self.row,i)[0].gpu,b.choose(self.row,i)[0].gpu)

    def test_deferred_worker_and_explicit_release(self):
        r=Router(self.plan,"queue",self.fit,47)
        d=DeferredChoice(r,self.row,0)
        self.assertEqual(len(d),1)
        self.assertIsNone(d.worker)
        self.assertEqual(d[0],d[0])
        self.assertEqual(d.worker.active,1)
        r.release(d.worker,d.receipt,{"status":"FAILED"},None,None)
        self.assertEqual(d.worker.active,0)
        self.assertEqual(d.worker.work,0.)

    def test_feedback_uses_completed_requests_and_minimum_count(self):
        r=Router(self.plan,"feedback",self.fit,47)
        for i in range(11):
            w,d=r.choose(self.row,i,0)
            r.release(w,d,{"status":"OK","output_ids":[1,2,3]},
                      {"tpot_ms":14.},{"num_spec_steps":1,"num_draft_tokens":7,
                                       "num_accepted_draft_tokens":1},current=i)
        self.assertEqual(r.updates,[])
        w,d=r.choose(self.row,11,0)
        r.release(w,d,{"status":"OK","output_ids":[1,2,3]},
                  {"tpot_ms":14.},{"num_spec_steps":1,"num_draft_tokens":7,
                                   "num_accepted_draft_tokens":1},current=11)
        self.assertEqual(r.updates[0]["completed_samples"],12)
        self.assertEqual(r.updates[0]["proposals"],84)
        self.assertEqual(r.updates[0]["rounds"],12)

    def test_capacity_requires_sustained_and_keeps_the_bracket(self):
        base=dict(system="H9",method="dflash",workload="w6",budget=3,protocol="A",
                  evidence="SUSTAINED_HELDOUT",primary_feasible=True)
        rows=[base|dict(qps=2.,goodput=1.95,run="low1"),
              base|dict(qps=2.,goodput=1.90,run="low2"),
              base|dict(qps=4.,goodput=3.95,run="mid",evidence="SCREENING_HELDOUT"),
              base|dict(qps=6.,goodput=4.93,run="high",primary_feasible=False)]
        r=list(table_capacity(rows))[0]
        self.assertEqual(r["maximum_measured_sustainable_qps"],2.)
        self.assertEqual(r["minimum_tested_infeasible_qps_above"],6.)
        self.assertAlmostEqual(r["peak_feasible_goodput"],1.925)
        self.assertEqual(r["starts_at_capacity"],2)

    def test_arrival_window_count_uses_the_actual_open_loop_generator(self):
        n,last=points_at(6.4,850641,198.)
        actual=scheduled(n+1,6.4,"poisson",850641)
        self.assertEqual(actual[n-1],last)
        self.assertLessEqual(last,198.)
        self.assertGreater(actual[n],198.)

    def test_tail_interval_requires_distinct_documents(self):
        rows=[dict(document="repeat",values=[12.]) for _ in range(50)]
        self.assertIsNone(tail_ci(rows,0,draws=30))
        rows.extend(dict(document=str(i),values=[12.]) for i in range(4))
        self.assertEqual(tail_ci(rows,0,draws=30),[12.,12.])

    def test_prefill_interval_needs_an_ordered_split_request(self):
        row=dict(status="OK",scheduled=1.,p_send=1.1,p_ready=1.4,token_times=[1.6])
        p, resume = prefill_intervals(row)
        self.assertAlmostEqual(p,300.)
        self.assertAlmostEqual(resume,200.)
        self.assertEqual(prefill_intervals(row|dict(p_ready=None)),(None,None))
        self.assertEqual(prefill_intervals(row|dict(p_ready=1.7)),(None,None))

    def test_gate_must_use_the_exact_physical_allocation_and_ordered_k_vector(self):
        study=dict(gpus=[3,4,5,6,7],method="dflash",workload="w6",require_cancellation=True)
        arm=dict(ks=[7,15,7],producer_k=15,layout="2p_3dv")
        record=dict(status="QUALIFIED_GREEDY",physical_gpus=study["gpus"],
                    method="dflash",workload="w6",layout="2p_3dv",
                    worker_ks=[7,15,7],producer_k=15,cancellation_qualified=True)
        self.assertEqual(len(qualified([record],study,arm)),1)
        self.assertFalse(qualified([record],study,arm|dict(ks=[7,7,15])))
        self.assertFalse(qualified([record],study|dict(gpus=[0,1,2,3,4]),arm))
        self.assertFalse(qualified([record|dict(cancellation_qualified=False)],study,arm))

    def test_deferred_physical_event_copies_mutable_fields(self):
        sink=BufferedSink("/unused","test",1)
        batch=dict(requests=[17,23],shape=[2,64])
        sink.write("target_submit",11,batch=batch)
        batch["requests"][0]=99
        batch["shape"].append(5)
        self.assertEqual(sink.buffer[0]["batch"],dict(requests=(17,23),shape=(2,64)))

    def test_selection_prefers_matched_development_safeguards(self):
        spec=dict(method="dflash",workload="w6",gpus=[0,1,2],require_cancellation=True)
        def cell(run,ks,qps,policy,gp,e2e):
            return spec|dict(run=run,workers_k=ks,producer_k=15,layout="1p_2dv",qps=qps,
                evidence="DEVELOPMENT_SCREEN",heterogeneous=len(set(ks))>1,policy=policy,
                goodput=gp,primary_feasible=True,attainment=1.,tpot_ms_p95=6.,
                ttft_ms_p95=600.,e2e_ms_p95=e2e,throughput_tok_s=500.)
        items=[cell("hom6",[15,15],6,"rr",5.8,900.),
               cell("hom8",[15,15],8,"rr",7.5,1000.),
               cell("safe",[7,15],6,"hswa",5.9,920.),
               cell("unsafe",[7,15],8,"hswa",7.9,1200.)]
        cert=[dict(method="dflash",workload="w6",layout="1p_2dv",physical_gpus=[0,1,2],
               status="QUALIFIED_GREEDY",producer_k=15,worker_ks=ks,cancellation_qualified=True)
               for ks in ([15,15],[7,15])]
        result,_=choose(items,spec,"H9",POLICIES,cert)
        self.assertEqual(result["best_selection_run"],"safe")
        self.assertTrue(result["development_safeguard_met"])

    def test_load_aware_uses_the_registered_nearest_rate(self):
        case=dict(method="dflash",workload="w6",gpus=[0,1,2],target_qps=4.)
        base=dict(method="dflash",workload="w6",gpus=case["gpus"],layout="1p_2dv",
            workers_k=[15,15],producer_k=15,policy="rr",heterogeneous=False,
            evidence="DEVELOPMENT_SCREEN",tpot_ms_p95=6.,ttft_ms_p95=600.,
            e2e_ms_p95=1200.,throughput_tok_s=1000.,primary_feasible=True,attainment=1.)
        entries=[base|dict(run="near",qps=4.,goodput=3.9),base|dict(run="far",qps=8.,goodput=7.9)]
        cert=[dict(method="dflash",workload="w6",layout=base["layout"],
                   physical_gpus=case["gpus"],status="QUALIFIED_GREEDY",producer_k=15,
                   worker_ks=base["workers_k"])]
        result,_=choose(entries,case,"HOM",POLICIES,cert)
        self.assertEqual(result["best_selection_run"],"near")


if __name__=="__main__":
    unittest.main()
