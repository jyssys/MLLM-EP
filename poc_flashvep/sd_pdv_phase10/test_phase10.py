"""Contract tests for the joint search and its trace gate."""

import unittest

import numpy as np

from .architecture import frontier
from .correctness import gates
from .external_eval import full_pair, matched_trace, span_union
from .headroom import verify_match
from .mixed import mix
from .optimizer import candidate_space, project_donor, round_donor, select
from .serve import check, option
from .tp_activity import overlap, rank_map, union_intervals


class AllocationTests(unittest.TestCase):
    def test_fixed_budget_and_gate(self):
        gate={("dflash",7,5,"2p_3dv"):True,("dflash",15,5,"4p_1dv"):True,
              ("dflash",15,5,"3p_1dv"):True}
        choices=candidate_space("dflash",5,gate,8000)
        self.assertEqual([(k,w.p,w.dv) for k,w in choices],[(7,2,3),(15,4,1)])
        self.assertFalse(candidate_space("dflash",5,gate,40000))

    def test_joint_goal_has_feasibility_and_tpot_tie_break(self):
        rows=[dict(k=k,layout=l,predicted_attainment=a,predicted_goodput=g,tpot_p95_ms=t,
                   ttft_p95_ms=500.) for k,l,a,g,t in (
                       (7,"1p_2dv",.89,8.,5.),(15,"1p_2dv",.91,6.,11.),
                       (7,"2p_1dv",.94,5.8,9.))]
        self.assertEqual(select(rows)["selected"]["k"],7)
        self.assertIsNone(select(rows[:1])["selected"])
        self.assertEqual(select(rows[:1])["best_effort"],rows[0])

    def test_round_counts_are_kept_separate_from_proposal_length(self):
        rows=[[8192,256,False,"long_qa",i,256,True,[500.,8.,2540.,50.],
               [64,448,192,[0,0,0,64]],str(i)] for i in range(30)]
        r=round_donor(dict(rows=rows,workload="w3",path="source",features={}))
        self.assertEqual(r["valid"],30)
        self.assertEqual(r["prefix"].tolist(),[0.,0.,0.,1.])
        self.assertAlmostEqual(r["medians"][2],64/255)
        base=dict(prediction={"ttft_ms":{"p50":500.,"p95":560.},"tpot_ms":{"p50":8.,"p95":10.}},
                  modeled_demand={"out":{"mean":256.}})
        v,c=project_donor(r,base,[dict(cap=256,natural=False)],True)
        np.testing.assert_allclose(v[:,1],8.)
        np.testing.assert_allclose(v[:,2],2540.)
        np.testing.assert_allclose(c,256.)

    def test_match_does_not_use_output_length_as_input(self):
        a=[[200,10,True,"other",0.,5,True,[200.,10.,240.,10.],None,"x"]]
        b=[[*a[0][:5],6,*a[0][6:]]]
        verify_match([dict(rows=a,path="a"),dict(rows=b,path="b")])
        b[0][9]="different"
        with self.assertRaises(ValueError):
            verify_match([dict(rows=a,path="a"),dict(rows=b,path="b")])

    def test_runtime_refuses_a_tuned_batch_and_unlocked_evaluation(self):
        no_lock=type("Args", (),dict(x_lock=None))()
        for opts in (["--out","/tmp/dev","--batch","4096"],
                     ["--out","/tmp/dev","--batch","8192","--prefill-batch","4096"],
                     ["--out","/tmp/test_demo","--batch","8192"]):
            with self.assertRaises(ValueError):
                check(opts,no_lock,{})
        self.assertIsNone(check(["--out","/tmp/dev","--batch","8192"],no_lock,{}))
        with self.assertRaises(ValueError):
            option(["--batch","8192","--batch","8192"],"--batch")

    def test_new_short_pass_does_not_clear_an_inherited_hold(self):
        prior=[dict(method="dflash",k=15,budget=4,name="agg_tp4",scope="HOLD_RUNTIME_CORRECTNESS")]
        current=[dict(method="dflash",k=15,budget=4,layout="agg_tp4",qualified=True)]
        self.assertFalse(gates(prior,current)["dflash",15,4,"agg_tp4"])

    def test_mixed_bank_keeps_warm_sources_outside_measurement(self):
        a=[dict(id=f"a{i}",source=f"a{i}",prompt_sha256=f"h{i}",output_tokens=128)
           for i in range(20)]
        b=[dict(id=f"b{i}",source=f"b{i}",prompt_sha256=f"q{i}",output_tokens=1024)
           for i in range(20)]
        rows,n=mix(a,b,48,12,501)
        self.assertEqual(len(rows),60)
        self.assertEqual(n,28)
        self.assertFalse({r["source"] for r in rows[:12]} & {r["source"] for r in rows[12:]})
        self.assertEqual(sum(r["output_tokens"]==128 for r in rows[12:]),24)

    def test_external_physical_span_is_a_union_not_a_sum(self):
        self.assertEqual(span_union([(0,4),(3,8),(5,6),(9,12)]),11)
        self.assertEqual(span_union([]),0)
        left=[{"index":0,"output_ids":[10,11]}]
        self.assertEqual(full_pair(left,left,lambda x:x["index"])["exact"],1)
        right=[{"index":0,"output_ids":[10]}]
        self.assertEqual(full_pair(left,right,lambda x:x["index"])["status"],"HOLD_CORRECTNESS")

    def test_diagnostic_tp_log_requires_one_consistent_pid_per_rank(self):
        a="(Worker pid=123) INFO world_size=2 rank=0 local_rank=0"
        b="(Worker_TP1 pid=456) INFO world_size=2 rank=1 local_rank=1"
        self.assertEqual(rank_map(a+"\n"+b,["x","y"],{}),{(123,0):"x",(456,1):"y"})
        self.assertEqual(rank_map(a,["x","y"],{}),{})
        self.assertEqual(rank_map(a+"\n"+b,["x","y"],{"123":["y","x"]}),{})
        self.assertEqual(rank_map(a+"\n"+b.replace("456","123"),["x","y"],{}),{})

    def test_pairwise_pareto_keeps_a_ttft_tpot_tradeoff(self):
        row=dict(method="dflash",k=15,budget=3,gpus=[0,1,2],scenario="a",
                 width="FIXED_BALANCED",workload="w6",qps=6.4,evidence="NEW_ONLINE",
                 pd_layout="1p_2dv",agg_ttft_p95_ms=100.,pd_ttft_p95_ms=150.,
                 agg_tpot_p95_ms=12.,pd_tpot_p95_ms=8.,
                 agg_e2e_p95_ms=2600.,pd_e2e_p95_ms=2800.)
        a,b=frontier([row])
        self.assertTrue(a["ttft_tpot_nondominated"] and b["ttft_tpot_nondominated"])
        self.assertTrue(a["ttft_e2e_nondominated"])
        self.assertFalse(b["ttft_e2e_nondominated"])

    def test_tp_trace_match_omits_completion_but_not_arrivals_or_cap(self):
        ref=dict(manifest_sha256="x",workload="w6",method="dflash",k=15,qps=6.4,
                 arrival_seed=1,arrival="poisson",rows=[
                 dict(id=str(i),prompt_sha256=f"p{i}",requested_id=f"run-{i}-{i}",
                      expected_output_tokens=512,natural=True,scheduled=s,output_ids=[1,2])
                 for i,s in enumerate((1.,1.2))])
        paired=ref|dict(rows=[r|dict(scheduled=r["scheduled"]+389., output_ids=[1])
                              for r in ref["rows"]])
        self.assertTrue(matched_trace(ref,paired))
        paired["rows"][1]["expected_output_tokens"]=256
        self.assertFalse(matched_trace(ref,paired))

    def test_rank_activity_union_and_joint_interval(self):
        target=union_intervals([(0,5),(2,6),(9,12)])
        draft=union_intervals([(5,7),(6,8),(9,10)])
        self.assertEqual(target,[[0,6],[9,12]])
        self.assertEqual(overlap(target,draft),2)


if __name__=="__main__":
    unittest.main()
