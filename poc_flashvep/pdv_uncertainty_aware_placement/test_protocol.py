"""Check protocol chronology with small fixtures, independent of a GPU."""

import unittest

from .compare_profiles import compare
from .evaluate import adjudicate
from .portfolio import accept_incumbent, rung_limit
from .prefix_client import stop_rule
from .signals import offline_prefixes, snapshot


def point(rung, t, outstanding, v, arrivals, matured):
    return dict(rung=rung,cut_s=t,offered=rung,matured=matured,on_time_matured=matured,
                outstanding=outstanding,settled=rung-outstanding,valid_settled=rung-outstanding,
                v_submitted=arrivals,v_outstanding=v,d_submitted=rung*4,d_outstanding=3,blocking_v_outstanding=v,
                v_active_candidates=v*4)


class Protocol(unittest.TestCase):
    def test_future_completions_stay_hidden(self):
        x=dict(scheduled=12.,done=19.,status="OK",verified=True,final_ms=7000,
               verifications=[
                   dict(v_submit=14.,v_ready=15.,branches=["a"],blocking=True),
                   dict(v_submit=16.,v_ready=18.,branches=["a","b"],blocking=True),
                   dict(v_submit=18.,v_ready=19.,branches=["a"],blocking=True)])
        p=snapshot([x],zero=10.,cut=17.,deadline=6.)
        self.assertEqual((p["offered"],p["settled"],p["matured"],p["v_submitted"],p["v_outstanding"]),
                         (1,0,0,2,1))
        self.assertEqual(p["v_active_candidates"],2)
        q=snapshot([x],zero=10.,cut=21.,deadline=6.)
        self.assertEqual((q["settled"],q["matured"],q["on_time_matured"]),(1,1,0))

    def test_observed_grade_is_not_available_early(self):
        x=dict(scheduled=1.,done=2.,observed_complete=4.,status="OK",verified=True,final_ms=1000)
        q=snapshot([x],zero=1.,cut=3.,deadline=1.5)
        self.assertEqual((q["matured"],q["on_time_matured"]),(1,0))

    def test_phase_can_change_allocation_without_future(self):
        spec=dict(mode="generic",max_rung=512,min_rung=32)
        hist=[point(32,20,8,0,30,10),point(64,40,9,12,65,38),point(128,80,8,40,140,90)]
        self.assertTrue(stop_rule(spec,hist)["stop"])
        self.assertFalse(stop_rule(dict(spec,mode="verifier"),hist)["stop"])
        self.assertTrue(stop_rule(dict(spec,mode="queue"),hist)["stop"])
        self.assertTrue(stop_rule(dict(spec,mode="verifier",max_rung=128),hist)["stop"])

    def test_budget_reserve_includes_startup(self):
        plan=dict(arrival="constant",overhead_reserve_s=100,params=dict(qps=1.,arrival_seed=1))
        self.assertEqual(rung_limit(plan,130,128),0)
        self.assertEqual(rung_limit(plan,164,128),64)

    def test_offline_cut_only_uses_already_offered_rows(self):
        raw=dict(zero=2.,rows=[dict(scheduled=2.+i,done=3.+i,status="OK",verified=True,final_ms=1000.)
                              for i in range(65)])
        x=offline_prefixes(raw,30.)
        self.assertEqual([a["offered"] for a in x],[32,64])
        self.assertEqual([a["matured"] for a in x],[3,35])

    def test_no_eligible_and_unmeasured_are_distinct(self):
        measured = {"agg":dict(key="agg",eligible=True,goodput=2.,p95_ms=100)}
        r=adjudicate({"correct":"agg","abstention":None,"not_measured":"new"},measured,metric="goodput")
        self.assertEqual(r["methods"]["abstention"]["regret"],1.)
        self.assertIsNone(r["methods"]["not_measured"]["regret"])
        self.assertFalse(r["methods"]["not_measured"]["observed"])
        self.assertIsNone(adjudicate({"abstention":None},{},metric="goodput")["restricted_best"])

    def test_charge_profile_once_for_shared_repetitions(self):
        def row(name):
            choice={"profile_phase":"gen_v","profile_tri":"gen_v"}
            costs={"phase":dict(total_gpu_s=700.,budget_gpu_s=1000.,within_budget=True),
                   "tri":dict(total_gpu_s=1000.,budget_gpu_s=1000.,within_budget=True)}
            state={"key":"gen_v","eligible":True,"observed":True,"goodput":2.,"p95_ms":50.,
                   "regret":0.,"missed":False}
            return dict(experiment=name,choices=choice,profiling=costs,
                        results=dict(eligible_goodput=dict(methods={k:state for k in choice})))
        r=compare({("m1","2g"):[row("a"),row("b")]},
                  "profile_phase","profile_tri",objective="eligible_goodput")
        self.assertEqual(r["included_starts"],2)
        self.assertEqual(r["included_profiles"],1)
        self.assertEqual(r["families"][0]["charges_gpu_s"],[700.,1000.])
        self.assertAlmostEqual(r["families"][0]["cost_saved_fraction"],.30)
        self.assertTrue(r["families"][0]["comparable_pareto_improvement"])

    def test_probe_can_accept_incumbent_only_without_backlog_growth(self):
        row=dict(status="COLLECTED",feasible=True,count=128,reason="MATURED_DEADLINE_SUCCESS",
                 all_observations=[point(32,18,8,2,40,0),point(64,27,9,2,80,10),point(128,45,10,1,160,30)])
        self.assertTrue(accept_incumbent(row))
        self.assertFalse(accept_incumbent(dict(row,reason="REGISTERED_FIDELITY_CAP")))
        row["all_observations"][-1]["outstanding"]=26
        self.assertFalse(accept_incumbent(row))


if __name__=="__main__":
    unittest.main()
