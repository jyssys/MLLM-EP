import unittest

from .region import family,pressure_segments,rank,stronger_baseline,summarize_regions
from .nsight_activity import nearest_inside


def arm(name,rate,attain=.91,ttft=1,tpot=1,e2e=1):
    return dict(layout=name,goodput=rate,slo_attainment=attain,
                ttft_ms=ttft,tpot_ms=tpot,e2e_ms=e2e,tok_s=100)


class Regions(unittest.TestCase):
    def test_missing_arm_does_not_prove_all_infeasible(self):
        row=rank([arm("agg",0,attain=0)],["agg","pd"])
        self.assertEqual(row["status"],"UNMEASURED")
        self.assertEqual(row["unobserved"],"pd")

    def test_joint_gate_and_secondary_latencies(self):
        a=arm("agg",1.5,attain=.89,ttft=1)
        b=arm("pd",1.4,ttft=2,tpot=.9)
        row=rank([a,b],["agg","pd"])
        self.assertEqual(row["goodput_leader"],"pd")
        self.assertEqual(row["secondary"],"PARETO_TRADEOFF")
        self.assertEqual(row["best_ttft_ms"],"agg")

    def test_five_percent_is_not_clear_region(self):
        row=rank([arm("agg",2),arm("pd",1.91,e2e=.9)],["agg","pd"])
        self.assertEqual(row["status"],"NEAR_TIE")

    def test_known_unqualified_runtime_is_visible(self):
        row=rank([arm("agg",2),arm("pd",1.91)],["agg","pd"],admitted=["agg"])
        self.assertEqual(row["status"],"RUNTIME_INFEASIBLE")

    def test_long_output_hold_never_becomes_a_leader(self):
        held=arm("1pv_2d",3,ttft=.1)|dict(runtime_gate="HOLD_LONG_GREEDY")
        row=rank([arm("agg",2),held],["agg","1pv_2d"])
        self.assertEqual(row["runtime_excluded"],"1pv_2d")
        self.assertEqual(row["goodput_leader"],"agg")
        self.assertEqual(row["best_ttft_ms"],"agg")

    def test_observer_clean_control_is_not_ranked(self):
        clean=arm("agg",2)|dict(method="dflash",correctness_only=False,
                                profile_offset=False,observer_run=True)
        self.assertEqual(summarize_regions([clean],[]),[])

    def test_pressure_segments_use_scheduled_arrival_order(self):
        data={"rows":[{"scheduled":i} for i in reversed(range(512))]}
        status=[{"ttft"}]*384+[set()]*128
        fields=pressure_segments(data,status)
        self.assertEqual(fields["pressure_first128_slo_count"],128)
        self.assertEqual(fields["pressure_quartile_slo_count"],"[128, 0, 0, 0]")

    def test_baseline_summary_keeps_sole_eligible_hybrid(self):
        scope=dict(gpus="0,1",prompt_order_sha256="same",arrival_schedule_sha256="same",
                   offered_qps=1,batch_invariant=False,apc=False,requested_total_kv_gib=None,
                   correctness_only=False,profile_offset=False,method="dflash",k=15,
                   workload="w1",gpu_budget=2,qps=1)
        rows=[scope|arm("agg",.79,attain=.89)|dict(family="Agg",source="native"),
              scope|arm("pd_v",.80,attain=.91)|dict(family="PD/V",source="hybrid")]
        self.assertEqual(stronger_baseline(rows)[0]["eligibility"],"HYBRID_ONLY_ELIGIBLE")

    def test_family_definitions(self):
        self.assertEqual(family("2p_2dv"),"P/DV")
        self.assertEqual(family("1p_1d_2v_replicas"),"Full PDV")
        self.assertEqual(family("2pd_1v"),"PD/V")
        self.assertEqual(family("3pv_1d"),"PV/D")

    def test_launch_goes_to_innermost_range_not_previous_closed_range(self):
        rows=[dict(start=1,end=12),dict(start=4,end=10),dict(start=5,end=7)]
        starts=[r["start"] for r in rows]
        self.assertIs(nearest_inside(rows,starts,6),rows[2])
        self.assertIs(nearest_inside(rows,starts,8),rows[1])
        self.assertIs(nearest_inside(rows,starts,11),rows[0])
        self.assertIsNone(nearest_inside(rows,starts,12))
