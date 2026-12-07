import unittest

import numpy as np

from .activity import qualify,union
from .collect import region
from .device_series import active,merge
from .qualification import factorial,placement,quality
from .trace_audit import sweep


class MeasurementContracts(unittest.TestCase):
    def test_host_intervals_do_not_count_overlap_twice(self):
        self.assertEqual(sweep([("pd",0,5),("pd",2,4),("v_score",4,7)],0,10),
                         dict(pd=4,cross_role_overlap=1,v_score=2,host=3))

    def test_device_kernel_union_and_bins(self):
        starts=np.array([8,1,2,12],dtype=np.int64)
        ends=np.array([10,4,9,18],dtype=np.int64)
        a,b=merge(starts,ends)
        self.assertEqual(int(np.sum(b-a)),union(list(zip(starts,ends))))
        self.assertEqual(active(a,b,np.array([0,2,9,11,19])).tolist(),[0,1,8,9,15])

    def test_nonqualified_observer(self):
        run=dict(final_p50=20,final_p95=40,duration=50,verified=8,completed=8,accuracy=.75,warm_qualified=True)
        self.assertTrue(qualify((run,run,run))["qualified"])
        self.assertFalse(qualify((run,dict(run,final_p95=43),run))["qualified"])
        self.assertFalse(qualify((run,dict(run,verified=7),run))["qualified"])

    def test_regime_boundaries(self):
        self.assertEqual([region(n) for n in (None,.199,.2,.399,.4,.6,.6001,.8,.8001)],
            ["NOT_MEASURED","V_LIGHT","INTERMEDIATE_LOW","INTERMEDIATE_LOW","BALANCED",
             "BALANCED","INTERMEDIATE_HIGH","INTERMEDIATE_HIGH","V_DOMINATED"])


class ComparisonContracts(unittest.TestCase):
    def arm(self,layout="pdv,pdv",policy="original",arrival="same",epoch=1):
        d=dict(n=10,correct=8,correct_completion_goodput=2)
        return dict(path=layout+policy,layout=layout,offered=10,qps=2,manifest_sha256="frame",
                arrival_input_key=arrival,policy_key=policy,physical_gpus=[0,1],startup_epoch=epoch,
                generator_revision="g",verifier_revision="v",verified=10,complete=10,accuracy=.8,
                valid_verifier_run=True,qualified=True,deadline={"30":d},exact_problem_accuracy={"a":1,"b":0},
                policy={"kind":policy},final_ms={"p95":15},interactive={},host_v_share=.35,
                v_cap_candidates=0,native={"lanes":{}},scope="MEASURED_NATIVE_ONLINE_HOST_TRACE")

    def test_placement_rejects_policy_change(self):
        with self.assertRaises(ValueError):
            placement(self.arm(layout="pd,v",policy="optimized",epoch=2),self.arm(),30)
        result,_=placement(self.arm(layout="pd,v",epoch=2),self.arm(),30)
        self.assertEqual(result["final_p95_ratio"],1)

    def test_quality_rejects_missing_problem(self):
        with self.assertRaises(ValueError):
            quality(dict(self.arm(),exact_problem_accuracy={"a":1}),self.arm())

    def test_factorial_must_preserve_geometry(self):
        a,b,c,d=(self.arm(layout=l,policy=p) for l,p in
                 (("pdv,pdv","original"),("pdv,pdv","optimized"),("pd,v","original"),("pd,v","optimized")))
        self.assertEqual(factorial(a,b,c,d,30)["interaction_log_p95"],0)
        with self.assertRaises(ValueError):
            factorial(a,b,c,dict(d,layout="p,dv"),30)


if __name__=="__main__":
    unittest.main()
