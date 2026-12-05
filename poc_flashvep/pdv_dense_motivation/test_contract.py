"""CPU-only checks for verification and evidence accounting."""

from types import SimpleNamespace
import unittest

from .collect import connector_measurements, deadlines, exposed
from .gpm_counters import METRICS, integrals
from .numeric_score_audit import scalar
from .paired import boot, paired_results, policy_key
from .phase_baseline import capacity
from .profile_all import observer
from .process_rank_audit import auc
from .release_delay import eligible
from .run import DenseSearch, verification_complete
from .tp_native import grouped_lanes
from .viewer import group_key
from . import run


class FakeSearch(DenseSearch):
    def __init__(self, interval):
        self.a=SimpleNamespace(algorithm="beam",terminal_every=0,rounds=8,verify_every=interval,
                               semantic_steps=True,width=2,fanout=2,verifier="prm")

    async def generation(self,row,node,*,n,seed,out,name,round_id,step,parents,ordinal):
        event=run.prior.event(out,name,parents,phase="generation",round=round_id)
        event["ended"]=event["started"]
        return [dict(id=f"{name}.{i}",group=name,text=node["text"]+"A semantic reasoning step.\n\n",
                     ids=node["ids"]+[i],boundary=True,recent_content=True,finished=False)
                for i in range(n)]

    async def verification(self,row,nodes,out,name,round_id,ordinal,blocking):
        e=run.prior.event(out,name,[n["group"] for n in nodes],phase="verification",round=round_id)
        e.update(ended=e["started"],blocking=blocking,v_type="prm",
                 branches=[n["id"] for n in nodes],scores=[.6]*len(nodes))
        out["verifications"].append(e)
        return e["scores"]


class RunContract(unittest.IsolatedAsyncioTestCase):
    async def test_intervals_count_semantic_horizon(self):
        for interval in (1,2,4):
            with self.subTest(k=interval):
                out=dict(dag=[],verifications=[],formatting_continuations=0,unscored_fragments=0,
                         feedback_wait_ms=0.)
                engine=FakeSearch(interval)
                result,_,last=await engine.search({"seed":10},out,0)
                self.assertEqual(sum(x["blocking"] for x in out["verifications"]),8//interval)
                self.assertEqual(len(result["ids"]),9)
                self.assertEqual(last,"vfinal")
                status=run.prior.event(out,"answer",[last],phase="controller",selected=result["id"])
                status["ended"]=status["started"]
                out["status"]="OK"
                self.assertTrue(verification_complete(out))
                out["verifications"][-1]["scores"]=[]
                self.assertFalse(verification_complete(out))

    def test_missing_think_decision_is_not_verified(self):
        out=dict(status="OK",dag=[dict(id="answer",selected="x")],verifications=[
            dict(ended=3,branches=["x"],scores=[.999],v_type="think",v_decision_counts=[0])])
        self.assertFalse(verification_complete(out))
        out["verifications"][0]["v_decision_counts"]=[1]
        self.assertTrue(verification_complete(out))


class AnalysisContract(unittest.TestCase):
    def test_raw_completions_do_not_count_as_verified(self):
        valid=[dict(final_ms=29900,correct=True)]
        x=deadlines({},valid,[],20)[0]
        self.assertEqual(x["completed"],1)
        self.assertEqual(x["correct_verified_goodput"],0.)

    def test_native_transfer_summary_as_separate_histograms(self):
        values = {"vllm:nixl_xfer_time_seconds_count":4,"vllm:nixl_xfer_time_seconds_sum":.04,
                  'vllm:nixl_xfer_time_seconds_bucket{le="0.006"}':2,
                  'vllm:nixl_xfer_time_seconds_bucket{le="0.030"}':4,
                  'vllm:nixl_xfer_time_seconds_bucket{le="+Inf"}':4,
                  "vllm:nixl_bytes_transferred_sum":4096}
        row=connector_measurements({"lane":dict(role="d",counters=values)})["d"]
        self.assertEqual(row["bytes_transferred"],4096)
        self.assertEqual(row["transfer_wall"]["mean_ms"],10.)
        self.assertEqual(row["transfer_wall"]["p95_bucket_bounds_ms"],[6.,30.])

    def test_small_n_bootstrap_has_no_ci(self):
        self.assertIsNone(boot([.8, .85])["ci95"])

    def test_observer_gate_requires_both_difference_and_drift(self):
        def sample(x):
            return {"summary":dict({k:dict(p95=x,p99=x) for k in
                              ("ttft_ms","tpot_ms","tbt_ms","time_to_vote_ms")},failed=0)}
        ok,_=observer([sample(100),sample(104)],sample(103))
        not_ok,_=observer([sample(100),sample(108)],sample(104))
        self.assertTrue(ok)
        self.assertFalse(not_ok)

    def test_device_counters_require_supported_whole_windows(self):
        rows=[dict(role="v",start=i/4,end=(i+1)/4,**{m:(80. if i==0 else 40.) for m in METRICS})
              for i in range(4)]
        result=integrals(rows,"v",0.,1.,2)
        self.assertTrue(result["qualified_coverage"])
        self.assertAlmostEqual(result["graphics_active_pct"]["value_pct"],50.)
        self.assertAlmostEqual(result["graphics_active_gpu_s_per_offered"],.25)
        self.assertFalse(integrals(rows,"v",.1,1.,2)["qualified_coverage"])
        rows[1]["graphics_active_pct"]=None
        self.assertIsNone(integrals(rows,"v",0.,1.,2)["graphics_active_gpu_s_per_offered"])

    def test_auc_counts_ties_as_half_and_requires_both_labels(self):
        self.assertEqual(auc([(0.,False),(1.,True)]),1.)
        self.assertEqual(auc([(0.,True),(0.,False)]),.5)
        self.assertIsNone(auc([(0.,False)]))

    def test_viewer_never_merges_an_equal_trace_across_runtime_or_budget(self):
        base=dict(budget=2,trace_key="same",experiment="verify_m1_r1_ref_2")
        self.assertNotEqual(group_key(base),group_key(dict(base,budget=3)))
        self.assertNotEqual(group_key(base),group_key(dict(base,experiment="verify_m1_r1_tuned_2")))
        retry=dict(base,experiment="m1_bon4_two_gpu_load_agg_retry")
        self.assertEqual(group_key(retry),group_key(dict(base,experiment="m1_bon4_two_gpu_load")))

    def test_exposed_emissions_use_union_not_sum(self):
        row=dict(scheduled=0.,dag=[
            dict(id="arrival",phase="controller",started=0.,ended=0.,parents=[]),
            dict(id="g",phase="generation",started=0.,ended=5.,parents=["arrival"],
                 p_submit=0.5,p_ready=1.5,emissions=[dict(d_submit=2.,d_ready=4.),dict(d_submit=3.,d_ready=5.)]),
            dict(id="v",phase="verification",started=5.,ended=6.,parents=["g"],v_submit=5.1,v_ready=5.9),
            dict(id="answer",phase="controller",started=6.,ended=6.,parents=["v"]),
        ])
        result=exposed(row,True)
        self.assertAlmostEqual(result["d"],3000.)
        self.assertAlmostEqual(sum(result.values()),6000.)

    def test_phase_capacity_bottleneck_uses_role_coverage(self):
        demand=dict(p=.2,d=.6,v=.2)
        self.assertAlmostEqual(capacity(["pdv","pdv"],demand)["ideal_req_per_s_bound"],2.)
        full=capacity(["p","d","v"],demand)
        self.assertEqual(full["limiting_phase_subset"],"d")
        self.assertAlmostEqual(full["ideal_req_per_s_bound"],1/.6)

    def test_tp_lanes_are_not_replica_count(self):
        grouped = grouped_lanes([4,5], ["pdv","pdv"], 2, 2)
        self.assertEqual(grouped,[("agg",[4,5]),("v",[4,5])])
        self.assertEqual(grouped_lanes([0,1,2,3], ["p","d","v","v"], 1, 2),
                         [("p",[0]),("d",[1]),("v",[2,3])])
        with self.assertRaises(ValueError):
            grouped_lanes([4,5], ["pd","v"], 1, 2)

    def test_only_exact_numeric_equivalence_is_added(self):
        self.assertEqual(scalar("9.0"),scalar("9"))
        self.assertEqual(scalar(r"$4.48 \times 10^{-10}$"),scalar("4.48e-10"))
        self.assertEqual(scalar(r"\frac{1}{4}"),scalar("0.25"))
        self.assertNotEqual(scalar("0.2501"),scalar("0.25"))
        self.assertIsNone(scalar("9 m"))

    def test_release_control_only_delays_a_feedback_dependency(self):
        self.assertTrue(eligible("case-2",True,None))
        self.assertTrue(eligible("case-2",False,{"blocking":True}))
        self.assertFalse(eligible("case-warm-2",True,None))
        self.assertFalse(eligible("case-2",False,{"blocking":False}))

    def test_confirm_reports_hybrid_control_and_requires_calibration_for_claim(self):
        runs = []
        ids = list(range(128))
        for repeat in range(1,4):
            for i, (placement, p95) in enumerate([
                ("pdv,pdv,pdv",15000),("p,d,v",12000),("pd,pd,v",10000)
            ]):
                runs.append(dict(experiment=f"verify_m1_r{repeat}_tuned_3",scope="LIVE_DENSE_POLICY",
                    generator_rev="g",verifier_rev="v",algorithm="beam",width=4,qps=2.5,
                    verify_every=1,fanout=2,rounds=8,budget=3,trace_key=str(repeat),count=128,
                    layout=placement.split(","),accuracy=.75,warm={"qualified":True},dataset="held",
                    path=f"{repeat}/{placement}",startup_epoch=10*repeat+i,
                    final_ms={"p95":p95},tbt_ms={"p99":20},interactive={"decode_pass":127},
                    deadlines=[dict(deadline_s=t,valid_verified=128,verified_completion_goodput=2.,
                                    correct_verified_goodput=1.5) for t in (30,60)],
                    outcomes=dict(offered_ids=ids,correct_ids=ids[:96])))
        no_cal = paired_results(runs,{})
        self.assertTrue(all(not r["favorable_to_agg"] for r in no_cal["comparisons"]))
        known = {policy_key(runs[0]):{"deadline":30,"calibrated":True}}
        yes_cal = paired_results(runs,known)
        self.assertTrue(all(r["favorable_to_agg"] for r in yes_cal["comparisons"]))
        full = yes_cal["hybrid_comparisons"][0]
        self.assertFalse(full["favorable_to_hybrid"])
        self.assertEqual(full["ratios"]["final_p95"]["estimate"],1.2)


if __name__=="__main__":
    unittest.main()
