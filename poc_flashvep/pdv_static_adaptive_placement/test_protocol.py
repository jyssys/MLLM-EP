"""Check offered denominators, prefix decisions, and static scope."""

import unittest

from .client import interactive, snapshot, stop_rule
from .collect import serving
from .interactive_gate import guarded_windows
from .launch import LAYOUTS, MODEL
from .select import rank
from .tables import score_regrets


def state(n,m=0,r=0,i=0,j=0,backlog=0):
    return dict(rung=n,offered=n,matured=m,on_time_matured=r,i_matured=i,interactive_on_time=j,
                outstanding=backlog,p_outstanding=0,d_outstanding=0,v_outstanding=0)


class ProtocolTest(unittest.TestCase):
    def test_denominators(self):
        r = dict(status="OK",verified=True,scheduled=0,done=2,final_ms=2000,correct=True,
                 branches=[{"times":[10.,42.,74.]}])
        bad = dict(status="FAILED",verified=False,scheduled=1,done=10,branches=[])
        self.assertTrue(interactive(r))
        summary = serving([r,bad],0.,30)
        self.assertEqual([summary[k] for k in ("n","verified","on_time","i_joint")],[2,1,1,1])
        self.assertEqual(summary["common_verified_goodput"],1/31)
        self.assertEqual(summary["drain_s"],9)
        r["branches"][0]["times"] = [10.,46.,76.]
        self.assertFalse(interactive(r))

    def test_maturity_does_not_use_future(self):
        r = dict(status="OK",verified=True,scheduled=0,done=75,final_ms=75000,correct=True,
                 branches=[{"times":[10.,40.]}],generations=[],verifications=[])
        profile = snapshot([r],zero=0,cut=64,deadline=30)
        self.assertEqual((profile["i_matured"],profile["interactive_on_time"],profile["outstanding"]),(1,0,1))

    def test_do_not_prune_on_short_r_deadline_alone(self):
        spec = dict(mode="queue",max_rung=512)
        self.assertFalse(stop_rule(spec,[state(64,40,10,0,0)])["stop"])
        self.assertTrue(stop_rule(spec,[state(64,40,10,25,0)])["stop"])

    def test_growth_keeps_observation(self):
        spec = dict(mode="queue",max_rung=512)
        start = state(32,backlog=0)
        middle = state(64,backlog=25)
        end = state(128,100,100,48,1,backlog=55)
        self.assertEqual(stop_rule(spec,[start,middle,end])["reason"],"EXTEND_QUEUE")
        self.assertTrue(stop_rule(dict(spec,max_rung=128),[start,middle,end])["stop"])

    def test_layout_budget_and_generative_id(self):
        self.assertEqual(set(LAYOUTS), {2,3})
        self.assertEqual([len(LAYOUTS[k]) for k in (2,3)], [3,6])
        self.assertEqual(MODEL["m5think15"].verifier, "think15")
        self.assertIn("pv,pv,d",LAYOUTS[3].values())

    def test_service_objectives_rank_independently(self):
        a = dict(layout="h2v1",initial=True,eligible_R=True,eligible_I=True,
                 verified_goodput=1.5,i_pass=.97,p95_ms=12000,tpot_p95_ms=19,
                 ttft_p95_ms=300,tbt_p99_ms=24)
        b = dict(a,layout="pv2_d",initial=False,verified_goodput=1.4,tbt_p99_ms=21)
        self.assertEqual(rank([a,b],"R")[0]["layout"],"h2v1")
        self.assertEqual(rank([a,b],"I")[0]["layout"],"pv2_d")
        self.assertEqual(rank([a,b],"I",initial_only=True)[0]["layout"],"h2v1")

    def test_interactive_guard_checks_a_second_cohort(self):
        good = dict(status="OK",verified=True,scheduled=0,done=1,final_ms=1000,
                    branches=[{"times":[1.+k for k in range(130)]}])
        tail = dict(good,branches=[{"times":[1.+k for k in range(129)]+[170.]}])
        checkpoints = [state(64),state(128),state(256)]
        short = guarded_windows([good]*128,checkpoints[:2])
        sustained = guarded_windows([good]*128+[tail]*22+[good]*106,checkpoints)
        self.assertIn("I_OBSERVATION_INSUFFICIENT",short["gate_reasons"])
        self.assertEqual(sustained["gate_reasons"],["I_WINDOW_BELOW_95_PERCENT"])
        self.assertEqual(sustained["windows"][1]["tbt_violation"],22)
        self.assertEqual(sustained["windows"][1]["tpot_violation"],0)

    def test_metric_specific_regret_and_denominators(self):
        a = dict(layout_id="a",architecture="A",warm_jit_qualified=True,eligible_R=True,
                 final_p95_ms=1000,verified_goodput=1.8,correct_goodput=1.5,reasoning_pct=90.)
        b = dict(a,layout_id="b",architecture="B",final_p95_ms=1250,verified_goodput=2.,
                 correct_goodput=1.4,reasoning_pct=100.)
        c = dict(a,layout_id="c",architecture="C",final_p95_ms=900,verified_goodput=1.,
                 correct_goodput=.8,reasoning_pct=50.,eligible_R=False)
        diag = score_regrets([a,b,c],b,"R",complete=True,eligible_in_calibration={"b","c"})
        self.assertEqual(diag["final_p95_regret"],.25)
        self.assertEqual(diag["verified_gp_regret"],0.)
        self.assertAlmostEqual(diag["correct_gp_regret"],1-1.4/1.5)
        self.assertEqual(diag["calibration_missed_eligible"],1)
        missed = score_regrets([a,b,c],c,"R",complete=True,eligible_in_calibration={"c"})
        self.assertEqual(missed["slo_gap_pp"],50.)
        self.assertIsNone(missed["final_p95_regret"])
        self.assertEqual(missed["verified_gp_regret"],1.)
        self.assertTrue(missed["missed_eligible_selection"])
        none = score_regrets([c],None,"R",complete=True,eligible_in_calibration=set())
        self.assertIsNone(none["verified_gp_regret"])


if __name__=="__main__":
    unittest.main()
