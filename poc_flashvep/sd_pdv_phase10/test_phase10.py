"""Contract tests for the joint search and its trace gate."""

import unittest

import numpy as np

from .headroom import verify_match
from .optimizer import candidate_space, project_donor, round_donor, select
from .serve import check, option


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


if __name__=="__main__":
    unittest.main()
