"""Protect the evidence and topology contracts before inference launches."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .candidate_registry import context_feasible,legal,native_layout
from .common import digest,write
from .communication_accounting import edge,position_cycles
from .deployment_launcher import serving_args
from .deployment_optimizer import select
from .history_builder import assign,frozen_bank
from .history_dataset import accepted_stats
from .evaluation import online_diagnostics
from .latency_predictor import SLO,feature_vector
from .service_demand_model import DemandFit
from .test_contracts import scheduled


class ExperimentContract(unittest.TestCase):
    def test_stratified_group_split(self):
        pairs=[(str(x),"area"+str(x%3)) for x in range(70)]
        key=assign(pairs,773)
        self.assertEqual(sum(v=="test" for v in key.values()),7)
        self.assertEqual(key,assign(reversed(pairs),773))
        with self.assertRaises(ValueError):
            assign(pairs+[("3","other")],773)

    def test_shard_uses_disjoint_warmups(self):
        with TemporaryDirectory() as d:
            a=Path(d)/"a.json"
            b=Path(d)/"b.json"
            rows=[dict(id=str(i),document_group=str(i),prompt_sha256=str(i)) for i in range(16)]
            write(a,dict(rows=rows))
            frozen_bank(a,b,48,8,23)
            from .common import read
            r=read(b)["rows"]
            warm={x["document_group"] for x in r[:8]}
            self.assertFalse(warm & {x["document_group"] for x in r[8:]})
            self.assertEqual(len(r),56)

    def test_budget_counts_ranks(self):
        a=native_layout("agg_tp2",6)
        self.assertEqual((a.agg,a.compute_gpus),(3,6))
        with self.assertRaises(ValueError):
            native_layout("agg_tp2",5)
        with self.assertRaises(ValueError):
            native_layout("pd_tp2",3)
        self.assertTrue(all(l.compute_gpus==5 for l in legal(5)))
        self.assertFalse(context_feasible(a,22000))

    def test_joint_probability_is_not_the_product(self):
        y=np.asarray([[6000,1,7,5],[10,80,7,5],[1,1,7,5]])
        p=SLO().pass_vector(y,[128,128,128],np.ones(3,dtype=bool))
        self.assertAlmostEqual(p.mean(),1/3)
        self.assertEqual(SLO().pass_vector(y, [128,128,128],
                                           np.asarray([1,1,0],dtype=bool)).sum(),0)

    def test_selector_distinguishes_infeasible(self):
        def row(name,att,lower,gp,ttft):
            return dict(layout=name,slo_attainment=att,attainment_low=lower,
                        slo_goodput=gp,prediction=dict(ttft_ms=dict(p95=ttft)))
        a=[row("agg",.89,.85,9.,30),row("pd",.80,.77,8.,20)]
        self.assertIsNone(select(a,SLO())["selected"])
        self.assertEqual(select(a,SLO())["best_effort"],"agg")
        b=[row("agg",.91,.87,9.1,30),row("pd",.95,.91,9.,120)]
        self.assertEqual(select(b,SLO())["selected"],"pd")
        self.assertEqual(select(b,SLO(),uncertainty=False)["selected"],"agg")

    def test_forecast_uses_exact_output_contract(self):
        d=dict(speculative_decoding=dict(num_spec_steps=3,num_draft_tokens=15,
              num_accepted_draft_tokens=3,acceptance_histogram=[1,1,1]))
        self.assertEqual(accepted_stats(d),[3,15,3,[1,1,1]])
        d["speculative_decoding"]["num_accepted_draft_tokens"]=4
        self.assertIsNone(accepted_stats(d))

    def test_acceptance_ablation_removes_its_progress_terms(self):
        demand=DemandFit([],[])
        layout=native_layout("pd",2)
        x=dict(n=64,qps=1.4,input_mean=1024,input_p95=1024,cap_mean=512,
               arrival_window_s=45.,natural=0.,arrival="poisson",domain=[0.]*7)
        inputs=[dict(input_tokens=1024,natural=False,cap=512,domain="math")]
        blind=demand.workload("dflash",15,layout,x,inputs,"M2_no_acceptance")
        default=demand.workload("dflash",15,layout,x,inputs,"M2_average")
        self.assertIsNone(blind["acceptance"])
        self.assertIsNone(blind["rounds_per_request"])
        self.assertIsNone(blind["d_gpu_ms_per_token"])
        self.assertEqual(blind["round_gpu_ms"],default["round_gpu_ms"])
        self.assertLess(len(feature_vector("dflash",15,layout,x,inputs,blind,"M2_no_acceptance")),
                        len(feature_vector("dflash",15,layout,x,inputs,default,"M2_average")))

    def test_queue_counts_per_role_and_retains_failed_requests(self):
        data=dict(zero=100.,queue=[
             [dict(role="p",time=100+i, lines=["vllm:num_requests_waiting{model='x'} "+str(i)]),
              dict(role="p",time=100.01+i, lines=["vllm:num_requests_waiting{model='x'} "+str(i)])]
             for i in range(21)])
        offered=[(1024,64,False,"math",i,64,i!=0,[5.,8.,30.,10.],None,str(i)) for i in range(512)]
        stat=online_diagnostics(data,dict(rows=offered),SLO(),20.)
        self.assertEqual(stat["queue_peak"],{"p":40.})
        self.assertAlmostEqual(stat["queue_growth_req_s"]["p"],2.)
        self.assertEqual(stat["ordered_arrival_quartiles"][0],dict(offered=128,completed=127,passed=127))
        self.assertEqual(sum(stat["nonexclusive_slo_failures"].values()),1)
        self.assertEqual(stat["nonexclusive_slo_failures"]["incomplete"],1)

    def test_remote_account_excludes_common_and_unresolved_work(self):
        a=dict(end=100)
        b=dict(start=200)
        phases=[dict(kind="SAMPLE",ranges=[[100,130]])]
        proto=[(110,170,"v_to_d_control_protocol",3),
               (160,195,"target_blocking_cpu_copy_or_prior_gpu",3)]
        x=edge(a,b,phases,proto)
        self.assertEqual(x["identified_remote_ns"],40)
        self.assertEqual(x["common_gpu_ns"],30)
        self.assertEqual(x["noncommon_gap_ceiling_ns"],70)
        self.assertEqual(x["unresolved_ns"],30)

    def test_bursty_pattern_has_reproducible_arrivals(self):
        a=scheduled(48,2.5,"bursty",774)
        self.assertEqual(a,scheduled(48,2.5,"bursty",774))
        self.assertNotEqual(a,scheduled(48,2.5,"poisson",774))
        self.assertTrue(all(x<y for x,y in zip(a,a[1:])))

    def test_launcher_rejects_changed_bank_or_gpu_set(self):
        with TemporaryDirectory() as d:
            bank=Path(d)/"x.json"
            write(bank,dict(test=True))
            c=dict(gpus=[0,1],repeats=1,bank=str(bank),bank_sha256=digest(bank),arrival="poisson",
                   workload="x",qps=3,n=20,warm=6,seed=7,context=18432)
            out=Path(d)/"out"
            with self.assertRaises(ValueError):
                serving_args(c,["agg"],"dflash",15,"2,3",12345,Path(d),out,"native",0)
            c["bank_sha256"]="bad"
            with self.assertRaises(ValueError):
                serving_args(c,["agg"],"dflash",15,"0,1",12345,Path(d),out,"native",0)

    def test_interrupted_lease_preserves_completed_layouts(self):
        from .deployment_launcher import continue_args
        cmd=["--seed","7","--layouts","agg_tp2,agg,1p_3dv,2p_2dv,3p_1dv","--port","20100"]
        followup=continue_args(cmd,["agg_tp2","agg"])
        self.assertEqual(followup,["--seed","7","--layouts","1p_3dv,2p_2dv,3p_1dv","--port","20100"])
        self.assertEqual(cmd[3],"agg_tp2,agg,1p_3dv,2p_2dv,3p_1dv")
        with self.assertRaises(ValueError):
            continue_args(cmd,["4p_1dv"])
        with self.assertRaises(ValueError):
            continue_args(cmd,cmd[3].split(","))


if __name__=="__main__":
    unittest.main()
