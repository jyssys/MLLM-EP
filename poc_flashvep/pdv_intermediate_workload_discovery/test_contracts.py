from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .activity import capture,qualify,union
from .collect import region
from .device_series import active,merge
from .queue_bins import by_window
from .qualification import factorial,placement,quality
from .trace_audit import sweep
from .viewer import frame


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

    def test_colocated_sampler_requires_both_native_roles(self):
        row=dict(zero=1.,rows=[dict(done=1.1)])
        ready=dict(active_gpu_processes=[{"pid":"19","uuid":"same"},{"pid":"31","uuid":"same"}],
                   lanes=[dict(role=role,gpu=[0],uuids=["same"]) for role in ("agg","v")])
        with TemporaryDirectory() as d:
            root=Path(d)
            def stream(stem):
                (root/f"{stem}.kernels").write_bytes(pack("<QQIIII",1_001_000_000,1_014_000_000,0,0,0,0))
                (root/f"{stem}.meta").write_text(
                    "enabled,0,0,1000000000,1000000000,1000000000,0,0,0\n"
                    "disabled,0,0,1200000000,1200000000,1200000000,1,0,0\n")
            stream("agg.gpu0.pid19")
            result=capture(root,row,ready)
            self.assertEqual(result["observational_problems"],["No observable kernels for role v on GPU 0."])
            stream("v.gpu0.pid31")
            result=capture(root,row,ready)
            self.assertEqual(result["observational_problems"],[])
            self.assertFalse(result["physical_share_unambiguous"])
            self.assertIsNone(result["captured_v_share"])
            self.assertAlmostEqual(result["overlap_role_seconds"],.013)

    def test_regime_boundaries(self):
        self.assertEqual([region(n) for n in (None,.199,.2,.399,.4,.6,.6001,.8,.8001)],
            ["NOT_MEASURED","V_LIGHT","INTERMEDIATE_LOW","INTERMEDIATE_LOW","BALANCED",
             "BALANCED","INTERMEDIATE_HIGH","INTERMEDIATE_HIGH","V_DOMINATED"])

    def test_native_queue_windows_use_histogram_deltas(self):
        def sample(t, n, total):
            return dict(workers=[dict(time=t, worker="v1", role="v", lines=[
                f"vllm:request_queue_time_seconds_count{{engine=\"0\"}} {n}",
                f"vllm:request_queue_time_seconds_sum{{engine=\"0\"}} {total}"])])
        data = dict(zero=10, capacity_counters=[sample(10, 3, 2), sample(12, 5, 3),
                                                 sample(15, 6, 3.5), sample(17, 0, 0)])
        result = by_window(data, [0,2,7])
        self.assertEqual(result[0,"v"]["native_sequence_completions"], 2)
        self.assertEqual(result[0,"v"]["native_queue_mean_ms"], 500)
        self.assertNotIn((1,"v"),result)

    def test_failed_request_view_preserves_arrival_and_failure(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            ready=root/"ready.json"
            ready.write_text('{"lanes":[{"role":"v","gpu":[0]}]}')
            raw_row=dict(id="failure",scheduled=11.,done=20.,status="FAILED",error="TimeoutError: diagnostic details")
            raw_row["dag"]=[dict(id="verify",phase="verification",parents=[],started=12.,v_submit=12.)]
            raw=dict(rows=[raw_row],zero=10.,settings=dict(ready=str(ready)))
            run=dict(path="raw.json.gz",settings={},experiment="case",case="case",arm="arm",sha256="hash",
                     arrival_input_key="trace",dataset="math",verifier_revision="v",generator_revision="g",
                     qps=1,offered=1,qualified=True,final_ms={"p95":None},accuracy=0,verified=0,
                     deadline={"30":{}},interactive={"decode_pass":0})
            with patch("poc_flashvep.pdv_intermediate_workload_discovery.viewer.raw",return_value=raw):
                rendered=frame(run,root,None)
            actual=rendered["requests"][0]
            self.assertIsNone(actual["correct"])
            self.assertEqual(actual["failure"],"TimeoutError")
            self.assertEqual(actual["events"],[])
            self.assertEqual(rendered["q_v"],[[0,0],[2.,1],[10.,0]])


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
