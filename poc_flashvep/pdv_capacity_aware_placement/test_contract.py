"""Check deployment, time-window, and data-leakage contracts on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import baselines, budget, capacity, cost, final_runner, optimizer, protocol
from .demand import Workload, work_shape
from .evaluate import match_frozen, paired_results, problem_pairs, quality_delta
from .protocol_grid import PORTS, design
from .measure import edge_cohorts, iteration_histograms, sustained
from .online import arrivals, mix_indices, warm_schedule
from .placement import GIB, Placement, enumerate_placements, explain_memory


class Contract(unittest.TestCase):
    def test_rechecked_warm_protocol_does_not_change_the_measured_policy(self):
        import json
        from .confirmation import warm_recheck

        a="pdv/pdv/pdv/pdv/pdv/pdv/pdv/pdv:g1v1"
        b="pd/pd/pd/pd/pd/v/v/v:g1v1"
        def case(key):
            arms=[dict(name="matched_online",manifest="held",args=[
                "--algorithm","beam","--warm","48","--warm-wave","48",
                "--qps","6.25","--count","1024","--arrival-seed","927301",
            ])]
            return dict(name=key.replace("/","_").replace(":","_"),arms=arms)

        first, second=case(a),case(b)
        first["suite_base_port"]=17030
        cell=dict(gpus=list(range(8)),warm_manifest="cap_warm_load64",warm=48,
                  warm_open_loop=False,workload=dict(pair="m1"))
        source=dict(cell=cell, native_starts={"m1_old":dict(seed=927301,cases=[first,second])},
                    primary_level=0,input_sha256={},code_sha256={},
                    decisions={"3":dict(methods={"0":{"choice":a}},baselines={
                        "B6_TriInferStyle":{"choice":b},"B7_Empirical":{"key":b}})})
        with TemporaryDirectory() as tmp:
            original=Path(tmp)/"frozen.json"
            original.write_text(json.dumps(source))
            out=Path(tmp)/"recheck"
            warm_recheck(original,out,"m1_new")
            saved=json.loads((out/"confirmation.json").read_text())
            old=source["native_starts"]["m1_old"]
            new=saved["native_starts"]["m1_new"]
            self.assertEqual(old["seed"],new["seed"])
            self.assertEqual(saved["cell"]["gpus"],cell["gpus"])
            self.assertEqual(saved["choices"],{"a0":a,"b6_b7":b})
            for x,y in zip(old["cases"],new["cases"],strict=True):
                old_argv=x["arms"][0]["args"]
                new_argv=y["arms"][0]["args"]
                self.assertEqual(old_argv[:2]+old_argv[6:],new_argv[:2]+new_argv[6:-1])
                self.assertEqual(new_argv[2:6],["--warm","64","--warm-wave","8"])
                self.assertEqual(new_argv[-1],"--warm-open-loop")
            self.assertEqual(json.loads(original.read_text()),source)

    def test_compact_request_projection_keeps_failures_and_deadlines(self):
        from .measure import stats
        from .request_receipts import project

        data=dict(zero=100.,rows=[
            dict(id="a",prompt_sha256="a",scheduled=100.,done=102.,final_ms=2000.,
                 status="OK",dag=[],branches=[dict(times=[20.,40.])],verifications=[],correct=True),
            dict(id="b",prompt_sha256="b",scheduled=101.,done=105.,final_ms=None,
                 status="FAILED",dag=[],branches=[],verifications=[],correct=False),
        ])
        index=dict(path="native.gz",expect_v=False,count=2,complete=1,verified=0,correct=1,
                   duration_s=5.,final_ms=stats([2000.]),
                   interactive=dict(decode_pass=1,verified_joint=1),
                   service_deadlines=[dict(deadline_s=30,verified_or_cot_complete=1,correct_goodput=.2)])
        a,b=project(data,index)
        self.assertEqual((a["done_s"],b["done_s"]),(2.,5.))
        self.assertTrue(a["verified_or_cot"])
        self.assertFalse(b["verified_or_cot"])
        index["service_deadlines"][0]["verified_or_cot_complete"]=2
        with self.assertRaises(ValueError):
            project(data,index)

    def test_common_exposure_keeps_counts_and_checks_matching(self):
        from .denominator_audit import audit

        def run(key, n, duration):
            return dict(path=key, sha256=key, trace_key="same", count=128, startup_epoch=2,
                        gpus=(0, 1), duration_s=duration, sustained=dict(
                            observation_horizon_s=100., drain_s=duration-100.),
                        service_deadlines=[dict(deadline_s=30, verified_or_cot_complete=n,
                                                completion_goodput=n/duration)])

        runs = [run("A", 127, 111.), run("B", 128, 122.), run("C", 128, 121.)]
        truth = {r["path"]: dict(eligible=True, stability="CAPACITY_UNCERTAIN",
                                 p95_ms=p95, goodput=r["service_deadlines"][0]["completion_goodput"])
                 for r, p95 in zip(runs, (29000., 24000., 25000.), strict=True)}
        cell = dict(slo="reasoning", experiment="test", cohort="test", pair="M1", budget=2,
                    qps=1.28, count=128, deadline=30, trace_key="same", oracle="A",
                    layout_truth=truth, arms={k: dict(path=k, sha256=k, startup_epoch=2) for k in truth},
                    methods={"test": dict(choice="A", regret=0., structurally_supported=True,
                                          unmeasured_choice=False)})
        x, = audit(dict(cells=[cell]), runs)
        self.assertEqual(x["original_winner"], "A")
        self.assertEqual(x["common_exposure_winner"], "B")
        self.assertEqual(x["common_count_ties"], ["B", "C"])
        self.assertEqual(x["common_followup_s"], 130.)
        self.assertEqual(x["methods"]["test"]["common_exposure_regret"], 1/128)
        runs[1]["sustained"]["observation_horizon_s"] = 103.
        with self.assertRaises(ValueError):
            audit(dict(cells=[cell]), runs)

    def test_amc_rescore_normalizes_only_equal_integral_answers(self):
        from .contest_audit import amc_rescore

        keys=("literal","decimal","missing","unequal","timeout")
        manifest=dict(rows=[dict(id=k,task="amc23",answer="7.0",source_problem_id="m")
                            for k in keys])
        rows=[dict(id=k,task="amc23",status="OK",verified=True,correct=False,
                   answer=a,final_ms=5000.,done=10.)
              for k,a in zip(keys,("7","7.00",None,"7.01",None),strict=True)]
        rows[-1].update(status="FAILED",verified=False,final_ms=None,done=35.)
        result=amc_rescore(manifest,dict(rows=rows,zero=0.))
        self.assertEqual((result["offered"],result["verified"],result["missing_parsed_answer"]),(5,4,1))
        self.assertEqual((result["recorded_correct"],result["rescored_correct"]),(0,2))
        self.assertEqual(result["rescored_correct_verified_by_deadline"]["30"],2)
        self.assertFalse(rows[0]["correct"])

    def test_template_counts(self):
        self.assertEqual([len(list(enumerate_placements(n))) for n in (2,3,4,6,8)],[4,8,13,26,43])

    def test_tp_counts_and_physical_mapping(self):
        p=Placement(("pd","pd","v","v"),1,2)
        self.assertEqual(p.worker_counts(),{"p":2,"d":2,"v":1})
        self.assertEqual(p.native_groups((4,5,6,7))["v"],[[6,7]])
        self.assertEqual(Placement(("pd","v","pd","v"),1,2).key,p.key)

    def test_memory_infeasible_and_valid_split(self):
        kwargs=dict(gpu_bytes=80*GIB,gen_weight_bytes=28*GIB,verifier_weight_bytes=64*GIB,
                    gen_kv_bytes=12*GIB,verifier_kv_bytes=4*GIB)
        result=explain_memory(Placement(("pdv","pdv")),**kwargs)
        self.assertEqual(result["status"],"MEMORY_INFEASIBLE")
        result=explain_memory(Placement(("pd","v","v"),1,2),**kwargs)
        self.assertEqual(result["status"],"STRUCTURALLY_FEASIBLE")
        self.assertEqual(explain_memory(Placement(("pd","v"),1,2),**kwargs)["status"],"TP_GROUP_INFEASIBLE")

    def test_mismatched_layout_cannot_be_launched(self):
        with self.assertRaises(ValueError):
            Placement(("p","d","v")).native_groups((4,5,5))

    def test_arrival_prefix_is_independent_of_measurement_horizon(self):
        for kind in ("poisson","constant","bursty"):
            self.assertEqual(arrivals(kind,16,4.,91209),arrivals(kind,327,4.,91209)[:16])

    def test_constant_and_bursty_arrivals(self):
        self.assertEqual(arrivals("constant",3,2,1),[0,.5,1.])
        x=arrivals("bursty",16000,4.,23)
        self.assertTrue(all(a<b for a,b in zip(x,x[1:])))
        self.assertTrue(3.8<len(x)/x[-1]<4.2)

    def test_mix_uses_a_fixed_count(self):
        a=mix_indices(128,.25,19)
        self.assertEqual(len(a),32)
        self.assertEqual(a,mix_indices(128,.25,19))

    def test_representative_warm_keeps_count_and_uses_a_distinct_seed(self):
        cfg=SimpleNamespace(warm_open_loop=True,warm_wave=64,warm_gap=.035,
                            arrival_kind="poisson",qps=3.,arrival_seed=912348)
        grouped=warm_schedule(cfg,64)
        self.assertEqual([(start,len(offsets)) for start,offsets in grouped],[(0,8),(8,8),(16,48)])
        self.assertEqual(grouped[-1][1],arrivals("poisson",48,3.,cfg.arrival_seed+913))
        self.assertNotEqual(grouped[-1][1],arrivals("poisson",48,3.,cfg.arrival_seed))
        cfg.warm_open_loop=False
        self.assertEqual([len(o) for _,o in warm_schedule(cfg,64)],[64])

    def test_sustained_gate_does_not_allow_a_short_cohort(self):
        self.assertEqual(sustained(test_trace(128,False))["label"],"CAPACITY_UNCERTAIN")

    def test_clean_sustained_bound(self):
        self.assertEqual(sustained(test_trace(640,False))["label"],"STABLE_OBSERVED")
        self.assertEqual(sustained(test_trace(640,True))["label"],"UNSTABLE_OBSERVED")

    def test_window_sensitivity_reproduces_registered_window_and_keeps_short_load_unresolved(self):
        from .window_sensitivity import windows

        for raw,label in ((test_trace(640,False),"STABLE_OBSERVED"),
                          (test_trace(640,True),"UNSTABLE_OBSERVED")):
            variants=windows(raw,expect_v=True)
            main=next(r for r in variants if r["standard"])
            registered=sustained(raw)
            self.assertEqual(len(variants),9)
            self.assertEqual(main["label"],label)
            self.assertEqual(main["completion_coverage"],registered["valid_completions_over_arrivals"])
            self.assertEqual(main["backlog_growth_fraction"],registered["settled_capacity_samples"])
        short=windows(test_trace(128,False),expect_v=True)
        self.assertTrue(all(row["label"]=="INSUFFICIENT_WINDOW" for row in short))

    def test_burst_releases_same_groups_in_fixed_horizon(self):
        from .verifier_burst_probe import BURST_PERIOD, HORIZON, release

        n=450
        even=[release(i,n,False) for i in range(n)]
        burst=[release(i,n,True) for i in range(n)]
        self.assertEqual(len(even),len(burst))
        self.assertTrue(all(0<=a-b<=BURST_PERIOD and a<HORIZON for a,b in zip(even,burst)))
        self.assertTrue(all(round(value/BURST_PERIOD)==value/BURST_PERIOD for value in burst))
        self.assertLess(len(set(burst)),len(set(even)))

    def test_confirmation_changes_only_arrival_seed(self):
        from .confirmation import seed_case

        case=dict(arms=[dict(name="a",args=["--count","1024","--arrival-seed","9"])])
        changed=seed_case(case,19)
        self.assertEqual(changed["arms"][0]["args"],["--count","1024","--arrival-seed","19"])
        self.assertEqual(case["arms"][0]["args"][-1],"9")

    def test_renew_rejects_a_started_native_run(self):
        from .renew_unstarted import renew

        with TemporaryDirectory() as d:
            root=Path(d)
            src=root/"seal.json"
            name="m1_original"
            nxt="m1_retry"
            config=dict(seed=4,cases=[dict(name="agg")])
            optimizer.save(src,dict(scope="BLIND_FINAL_PLACEMENT_RECEIPT",
                native_starts={name:config},cell=dict(workload={"pair":"m1"}),decisions={"original":True}))
            optimizer.save(root/"leases"/(name+".json"),dict(status="BLOCKED",started_epoch=10,
                                                            error="TimeoutError: GPU wait"))
            with self.assertRaises(ValueError):
                renew(root,src,nxt,root/"wrong")

    def test_renew_keeps_decision_and_native_plan_identical(self):
        from .renew_unstarted import renew

        with TemporaryDirectory() as d:
            root=Path(d)
            src=root/"seal.json"
            old="m1_original"
            retry="m1_retry"
            suite=dict(cases=[dict(name="agg",suite_base_port=12500)])
            evidence=dict(scope="BLIND_FINAL_PLACEMENT_RECEIPT",sealed_epoch=25,
                native_starts={old:suite},cell=dict(workload={"pair":"m1"},seeds=[17]),
                decisions={"original":True})
            optimizer.save(src,evidence)
            optimizer.save(root/"leases"/(old+".json"),dict(status="BLOCKED",started_epoch=None,
                                                          error="TimeoutError: GPU wait"))
            renew(root,src,retry,root/"ready")
            import json
            got=json.loads((root/"ready"/"frozen_receipt.json").read_text())
            self.assertEqual(got["native_starts"],{retry:suite})
            for key in ("sealed_epoch","decisions","cell"):
                self.assertEqual(got[key],evidence[key])
            self.assertEqual(got["reservation_recovery"]["prior_scope"],old)

    def test_viewer_keeps_retry_reports_with_same_frozen_decision(self):
        from . import viewer

        with TemporaryDirectory() as d:
            root=Path(d)
            first,second,trial=(root/name for name in ("first.json","second.json","trial.json"))
            plan=dict(workload=dict(slo="reasoning"))
            rec=dict(cell=dict(name="m1_cell"),primary_level=0,decisions={"3":plan})
            optimizer.save(first,dict(rec,native_starts={"m1_initial":{}}))
            optimizer.save(second,dict(rec,native_starts={"m1_retry":{}}))
            optimizer.save(trial,dict(cells=[dict(experiment="m1_retry",slo="reasoning",seed=4,layout_truth={},
                oracle=None,scope="FINAL_HELD_OUT",missing_arms=[],trace_key="t",arms={},methods={})]))
            with patch.object(viewer,"predicted",side_effect=lambda p,r,n,k,a:dict(
                name=n,k=k,level=a,work=p["workload"],primary=None,replayed=None,shortlist=[],
                candidates={},model_sha="b",reports=[])):
                got=viewer.build([first,second],[(3,trial)],[],None)["cases"]
            self.assertEqual(len(got),1)
            self.assertEqual([x["name"] for x in got[0]["reports"]],["m1_retry"])
            self.assertEqual(got[0]["related_receipts"],[str(first),str(second)])

    def test_edge_cohorts_keep_failures_in_the_offered_count(self):
        rows=[dict(status="OK",verified=True,scheduled=float(i),final_ms=1000.) for i in range(5)]
        rows[-1]["verified"]=False
        got=edge_cohorts(rows,expect_v=True,n=2)
        self.assertEqual([(r["offered"],r["valid"],r["arrival_start_s"]) for r in got.values()],
                         [(2,2,0.),(2,1,3.)])
        self.assertEqual(edge_cohorts(rows,expect_v=True,n=3),{})

    def test_iteration_histograms_keep_warm_subtracted_bucket_deltas(self):
        p="vllm:iteration_tokens_total"
        a={'a':dict(role="d",counters={p+'_count':10,p+'_bucket{le="8.0"}':4,
                                      p+'_bucket{le="+Inf"}':10}),
           'b':dict(role="d",counters={p+'_count':3,p+'_bucket{le="8.0"}':4,
                                      p+'_bucket{le="+Inf"}':3})}
        d=iteration_histograms(a)["d"]
        self.assertEqual(d["lanes"],2)
        self.assertEqual(d["contributing_lanes"],1)
        self.assertEqual(d["cumulative"],[{"upper":8.,"count":4,"fraction":.4},
                                         {"upper":None,"count":10,"fraction":1.}])

    def test_fluid_queue_amplifies_unstable_pressure(self):
        w=Workload("m1","beam",4,1,8,2,4.,512,30,4,arrival="constant")
        self.assertLess(cost.finite_queue(w,.7)["wait_p95_s"],.001)
        self.assertGreater(cost.finite_queue(w,1.3)["wait_p95_s"],30.)

    def test_empirical_guard_transfers_only_the_same_search_with_slack(self):
        base=dict(pair="m1",algorithm="beam",width=4,interval=1,rounds=8,fanout=2,
                  qps=3.5,offered=512,deadline=30,budget=3,arrival="constant")
        w=Workload(**base)
        p=Placement(("pd","pd","v"))
        row=dict(layout=p.key,search_contract=list(w.shape),qps=4.65,bon_share=0.,
                 window_state="UNSTABLE_OBSERVED",arrival="poisson",
                 window_valid_rates=[2.20,2.23,2.25],path="prior_only")
        ref={"m1":{"loads":[row]}}
        guard=cost.empirical_capacity_guard(ref,w,p)
        self.assertTrue(guard["warn"])
        self.assertTrue(guard["arrival_transfer"])
        self.assertAlmostEqual(guard["optimistic_rate_req_s"],2.475)
        self.assertIsNone(cost.empirical_capacity_guard(ref,Workload(**{**base,"bon_share":.5}),p))
        self.assertIsNone(cost.empirical_capacity_guard(ref,Workload(**{**base,"offered":128}),p))
        good=dict(row,qps=3.6,arrival="bursty",window_state="STABLE_OBSERVED",path="positive")
        ref["m1"]["loads"].append(good)
        self.assertIsNone(cost.empirical_capacity_guard(ref,w,p))

    def test_saturated_rate_proxy_requires_same_shape_and_steady_windows(self):
        w=Workload("m1","beam",4,1,8,2,3.5,512,30,2)
        p=Placement(("pdv","pdv"))
        r=dict(layout=p.key,shape=["beam",4,1],qps=3.5,window_state="UNSTABLE_OBSERVED",
               window_valid_rates=[2.48,2.59,2.62],path="past",trace_key="trace")
        ref={"m1":{"loads":[r]}}
        self.assertAlmostEqual(capacity.sustained_rate_proxy(ref,w,p)["rate"],2.59)
        self.assertIsNone(capacity.sustained_rate_proxy(capacity.omit_trace(ref,"m1","trace"),w,p))
        self.assertIsNone(capacity.sustained_rate_proxy(ref,w,Placement(("pd","v"))))
        r["window_valid_rates"]=[1.4,2.6,2.7]
        self.assertIsNone(capacity.sustained_rate_proxy(ref,w,p))

    def test_local_saturated_rate_rejects_far_transfer_and_stable_witness(self):
        w=Workload("m1","beam",4,1,8,2,3.5,512,30,2)
        p=Placement(("pdv","pdv"))
        data=[dict(layout=p.key,shape=["beam",4,1],qps=q,
                   window_state="UNSTABLE_OBSERVED",window_valid_rates=vals,path=str(q))
              for q,vals in ((2.,[1.7,1.8,1.9]),(3.,[2.1,2.2,2.3]),(4.,[1.7,1.8,1.9]))]
        ref={"m1":{"loads":data}}
        proxy=capacity.local_sustained_rate_proxy(ref,w,p)
        self.assertEqual(proxy["support_qps"],[3.,4.])
        self.assertAlmostEqual(proxy["rate"],2.)
        self.assertAlmostEqual(proxy["highest_observed_window_rate"],2.3)
        self.assertIsNone(capacity.local_sustained_rate_proxy({"m1":{"loads":data[:1]}},w,p))
        data.append(dict(data[-1],window_state="STABLE_OBSERVED"))
        self.assertIsNone(capacity.local_sustained_rate_proxy(ref,w,p))

    def test_local_stable_floor_rejects_overload_and_distant_witnesses(self):
        w=Workload("m1","beam",4,1,8,2,2.,512,30,2)
        p=Placement(("pd","v"))
        data=[dict(layout=p.key,shape=["beam",4,1],qps=q,window_state=state,
                   window_valid_rates=windows,path=str(q))
              for q,state,windows in ((2.3,"STABLE_OBSERVED",[2.,2.1,2.2]),
                                      (2.5,"UNSTABLE_OBSERVED",[2.3,2.4,2.45]),
                                      (3.0,"STABLE_OBSERVED",[2.7,2.8,2.9]))]
        floor=capacity.observed_completion_floor({"m1":{"loads":data}},w,p,stable_local=True)
        self.assertEqual(floor["rate"],2.1)
        self.assertEqual(floor["path"],"2.3")

    def test_decode_cache_misses_are_not_charged_to_the_producer(self):
        native={"p":{"query_miss_tokens":1772335},"d":{"query_miss_tokens":3249211},
                "v":{"query_miss_tokens":None}}
        self.assertEqual(capacity.producer_cache_misses(native),{"p":1772335})

    def test_search_scaling_keeps_phase_units_distinct(self):
        a=work_shape(("bon",4,1,8,2))
        b=work_shape(("beam",4,1,8,2))
        self.assertEqual(a["groups"],1.)
        self.assertEqual(a["p"],1.)
        self.assertGreater(b["candidates"],a["candidates"])

    def test_phase_split_is_positive(self):
        x=baselines.partition_phase_counts(6,{"p":1.,"d":9.,"v":4.})
        self.assertEqual(sum(x.values()),6)
        self.assertGreaterEqual(min(x.values()),1)
        self.assertEqual(baselines.partition_phase_counts(2,{"p":1.,"d":9.,"v":4.}),{})

    def test_tied_goodput_defers_to_tail_latency(self):
        entries=[dict(key="late",feasible=True,goodput=2.,p95_ms=50.),
                 dict(key="soon",feasible=True,goodput=1.98,p95_ms=40.),
                 dict(key="bad",feasible=False,goodput=2.3,p95_ms=35.)]
        self.assertEqual(optimizer.group_rank(entries)[0]["key"],"soon")

    def test_final_records_cannot_enter_fit(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"runs.json"
            optimizer.save(path,{"runs":[dict(dataset="cap_extended_final_load512",path="a",experiment="walk")]})
            with self.assertRaises(ValueError):
                optimizer.read_training([path])

    def test_short_replay_requires_separate_path(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"rows.json"
            row=dict(dataset="cap_replay",path="raw",experiment="m1_final_beam_2g_replay",sha256="c")
            optimizer.save(path,{"runs":[row]})
            self.assertEqual(optimizer.read_training([path],matched_short_replay=True),[row])
            with self.assertRaises(ValueError):
                optimizer.read_training([path])

    def test_quality_repeats_are_not_independent_problems(self):
        before=dict(joined_quality=[dict(problem="a",ok=False),dict(problem="a",ok=True),
                                    dict(problem="b",ok=True)])
        after=dict(joined_quality=[dict(problem="a",ok=True),dict(problem="a",ok=True),
                                   dict(problem="b",ok=True)])
        self.assertEqual(problem_pairs(after,before),{"a":.5,"b":0.})
        self.assertEqual(quality_delta(after,before)["unique_paired"],2)

    def test_paired_warm_subset_does_not_remove_original_failed_start(self):
        rows=[]
        for start,ok,ratio in ((1,True,.7),(2,False,.4),(3,True,.8)):
            rows.append(dict(startup=[start,start+3],warm_pair_qualified=ok,
                             same_layout=False,actual_work_ratios={},quality_pairs={"a":0.},
                             p95_ratio=ratio,goodput_ratio=1.,tpot_p95_ratio=.7,tbt_p99_ratio=.7))
        pairs={("cell","candidate","baseline"):rows}
        all_attempts=paired_results(pairs)[0]
        qualified=paired_results(pairs,warm_only=True)[0]
        self.assertEqual(all_attempts["p95_ratio"]["measured_pairs"],3)
        self.assertEqual(qualified["warm_qualified_pairs"],2)
        self.assertEqual(qualified["attempted_pairs"],3)
        self.assertEqual(qualified["p95_ratio"]["measured_pairs"],2)
        self.assertAlmostEqual(qualified["p95_ratio"]["median"],.75)
        self.assertIsNone(qualified["p95_ratio"]["ci95"])

    def test_host_gate_excludes_overlap_and_terminal_verification(self):
        from .feedback_residency import window

        r=dict(scheduled=0.,done=10.,generations=[
            dict(started=1.,ended=3.,emissions=[]),dict(started=6.,ended=7.,emissions=[])],
            dag=[dict(id="g1",phase="generation",parents=[]),dict(id="v1",phase="verification",parents=["g1"]),
                 dict(id="g2",phase="generation",parents=["v1"]),dict(id="v2",phase="verification",parents=["g2"])],
            verifications=[dict(id="v1",blocking=True,v_submit=2.,v_ready=6.),
                           dict(id="v2",blocking=True,v_submit=7.,v_ready=9.)])
        observed=window([r],0.,10.)
        self.assertEqual(observed["observed_request_s"],10.)
        self.assertEqual(observed["blocking_without_own_generator_s"],3.)
        self.assertEqual(observed["fraction_request_s_in_v_gate_without_own_g"],.3)

    def test_protocol_grid_has_no_heldout_response_fields(self):
        cells=design(6)
        self.assertTrue({2,3,4,6,8}<={x["workload"]["budget"] for x in cells})
        self.assertTrue({"m1","m2","m3","m4","m5"}<={x["workload"]["pair"] for x in cells})
        self.assertTrue(all("accuracy" not in x and "trace_key" not in x for x in cells))

    def test_no_supported_shortlist_preserves_the_final_control(self):
        decision=dict(workload=design(6)[0]["workload"],methods={"6":{"shortlist":[]}},
                      baselines={"B6_TriInferStyle":{"shortlist":[]}})
        with patch.object(protocol,"predict",return_value=decision):
            receipt=protocol.replay({},design(6)[0])
        self.assertEqual(receipt["replay_status"],"NO_SUPPORTED_REPLAY_ARM")
        self.assertIsNone(receipt["suite"])

    def test_no_qualified_native_replay_uses_history_without_replay_credit(self):
        work=Workload("m1","beam",4,1,8,2,2.,128,30,2)
        placement=Placement(("pd","v"))
        bundle=dict(cost=dict(demand={},native_refs={}),calibrated=[])
        history={placement.key:dict(pass_rate=.98,decode_pass_rate=.10,goodput=1.8,p95_ms=12000.)}
        with patch.object(cost,"capacity_features",return_value={"role_s_per_request":dict(p=.1,d=1.,v=.8)}), \
             patch.object(baselines,"empirical",return_value=history), \
             patch.object(optimizer,"replay_rank",return_value=[]):
            got=optimizer.triinfer_control(bundle,work,[placement],{},stage_replay=[])
        self.assertEqual(got["choice"],placement.key)
        self.assertEqual(got["replay_used"],0)
        self.assertEqual(got["replay_kind"],"HISTORICAL_FALLBACK_NO_QUALIFIED_MATCHED_REPLAY")

    def test_failed_cell_does_not_prevent_following_cell(self):
        def fake(cfg,bundle,path,before,scheduled):
            if path=="first":
                scheduled.append("first_replay")
                raise ValueError("replay failed")
            self.assertEqual(before,["first_replay"])
            return dict(last_job="second_r1")
        with patch.object(final_runner,"process",side_effect=fake), patch("builtins.print"):
            succeeded,failed=final_runner.chain(SimpleNamespace(after=[]),{},["first","second"])
        self.assertEqual(succeeded,[{"last_job":"second_r1"}])
        self.assertEqual(failed[0]["queued"],["first_replay"])

    def test_native_listener_blocks_are_disjoint_under_parallel_final_scopes(self):
        groups={k:4 for k in ("m1_2","m2_2","m3_2","m4_2")}
        groups.update({"3":8,"4":13})
        ranges=sorted((start,start+160*n+128) for k,n in groups.items() for start in PORTS[k])
        self.assertTrue(all(x[1]<=y[0] for x,y in zip(ranges,ranges[1:])))
        self.assertLessEqual(ranges[-1][1],PORTS["6"][0])

    def test_frozen_measurement_rejects_cohort_content_change(self):
        cell=design(6)[0]
        w=Workload(**cell["workload"])
        key=Placement(("pd","v")).key
        receipt=dict(cell=cell,sealed_epoch=90.,input_sha256={"manifest":"planned"},
                     decision_scope=[key],replay={"received":{}})
        row=dict(dataset=cell["manifest"],pair=w.pair,count=w.offered,seed=cell["seeds"][0],gpus=cell["gpus"],
                 layout=["pd","v"],arrival_kind=w.arrival,qps=w.qps,budget=w.budget,
                 measurement_epoch=100.,manifest_sha256="planned",sha256="raw",path="test",
                 settings=dict(algorithm=w.algorithm,width=w.width,verify_every=w.interval,
                               rounds=w.rounds,fanout=w.fanout,bon_fraction=w.bon_share))
        match_frozen(row,receipt,0,"fixture")
        with self.assertRaises(ValueError):
            match_frozen(dict(row,manifest_sha256="changed"),receipt,0,"fixture")

    def test_replay_cost_charges_shared_arm_once_per_policy(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            exp="m1_final_test_replay"
            k1,k2="pd/v:g1v1","p/dv:g1v1"
            optimizer.save(root/exp/"progress.json",dict(gpus="0,1",cases=[
                dict(name=budget.arm_name(k1),began=20,ended=110,status="COLLECTED",clients=[]),
                dict(name=budget.arm_name(k2),began=112,ended=200,status="FAILED_STARTUP",clients=[]),
            ]))
            optimizer.save(root/"leases"/(exp+".json"),dict(gpus=[0,1],status="COLLECTED",
                started_epoch=18,experiment_ended_epoch=201,ended_epoch=204,requested_epoch=0))
            policy=dict(shortlist=[k1],choice=k1,replay_used=1)
            receipt=dict(cell=dict(name="m1_final_test",gpus=[0,1]),primary_level=6,
                replay=dict(requested=[k1,k2],received={k1:dict(qualified=True)}),decisions={"3":dict(
                    baselines={"B6_TriInferStyle":dict(policy,shortlist=[k1,k2])},
                    replayed_methods={"6":policy})})
            r=budget.replay_budget(root,receipt)
            charges={x["policy"]:x for x in r["charged"]}
            self.assertAlmostEqual(charges["A6"]["observed_arm_gpu_hours"],2*90/3600)
            self.assertEqual(charges["B6_TriInferStyle"]["attempted_arms"],2)
            self.assertEqual(charges["B6_TriInferStyle"]["qualified_arms"],1)
            self.assertAlmostEqual(r["union_reserved_gpu_hours"],2*183/3600)
            self.assertEqual(budget.collect_leases(root)["detected_adjacent_overlaps"],[])

    def test_training_budget_counts_devices_not_characters_in_native_receipt(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            trace=root/"m1_cal_test"/"arm"/"client.json.gz"
            optimizer.save(root/"m1_cal_test"/"progress.json",dict(gpus="4,5,6,7",cases=[
                dict(clients=[dict(command=["--out",str(trace),"--count","64"],began=0,ended=360)])]))
            info=root/"solver.json"
            optimizer.save(info,dict(initial_training_paths=[str(trace.relative_to(root))],
                                     development_paths=[],inputs=[]))
            result=budget.training_budget(root,[],info)
            self.assertAlmostEqual(result["fit_inputs_client_gpu_hours"],.4)
            self.assertAlmostEqual(result["short_fit_input_client_gpu_hours"],.4)
            self.assertEqual(budget.physical_gpus([4,5,6,7]),(4,5,6,7))
            with self.assertRaises(ValueError):
                budget.physical_gpus("4,4")


def test_trace(n, overload):
    return dict(zero=0.,rows=[
        dict(scheduled=i/4,done=(i/2 if overload else i/4)+2.5,status="OK",verified=True,
             generations=[],verifications=[],branches=[],final_ms=2500.)
        for i in range(n)])


if __name__=="__main__":
    unittest.main()
