import unittest
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .bi_path_probe import first_inputs
from .concurrency_tails import gap_buckets, mix_p99
from .dag_sim import run_graphs
from .generator_probe import pools
from .optimizer import capacity_replay, features, triinfer_style, unique_layouts
from .feedback_metrics import generator_descendants
from .interventions import v_route
from .native_counters import p95_bounds
from .replay import exact_work, frozen_think, recipe
from .run import Search, VerdictAdmission, choose_feedback_priority, grade
from .sandbox import run_case
from .search_equivalence import compare as compare_search, main as equivalence_main
from .suite import overlay
from .verifiers import llemma_steps, think_score, verdict_prompts, verify_other


class Contract(unittest.TestCase):
    def test_first_step_probe_keeps_seed_and_context_bound(self):
        data=dict(settings=dict(step_tokens=8, context=6, temperature=.6),
                  rows=[dict(status="OK", id="p", generations=[dict(round=0, parent_branch="root",
                            prompt=[1,2,3], seed=7, branches=["g0.0","g0.1"])])])
        row,=first_inputs(data,1)
        self.assertEqual((row["prompt"],row["seed"],row["max_tokens"],row["temperature"]),([1,2,3],7,2,.6))

    def test_gap_population_uses_local_first_delivery_not_interval_midpoint(self):
        row = lambda gpu, times: dict(status="OK", scheduled=5,
                                      generations=[dict(id="g", d_gpu=[gpu])],
                                      branches=[dict(group="g", times=times)])
        data=dict(rows=[row(0,[0,10,20]), row(0,[5,12]), row(1,[0,100])])
        counts=gap_buckets(data)
        self.assertEqual(counts, {1:[10,100],4:[10,7]})
        self.assertEqual(mix_p99({1:[1.,2.],4:[9.]},{1:1000,4:1}),2.)
        self.assertEqual(mix_p99({1:[1.,2.],4:[9.]},{1:1,4:5}),9.)

    def test_equivalence_cli_handles_no_completed_pairs(self):
        with TemporaryDirectory() as root:
            output=Path(root)/"pairs.json"
            with patch("sys.argv",["equivalence","--root",root,"--out",str(output)]):
                equivalence_main()
            self.assertEqual(json.loads(output.read_text())["pairs"],[])

    def test_matching_answers_do_not_hide_verifier_input_changes(self):
        def trace(v_token):
            row=dict(id="p", status="OK", generations=[], branches=[], correct=True,
                     selected_text="2", answer="2", verifications=[dict(id="v", inputs=[[v_token]], scores=[.5])])
            return dict(offsets_s=[0.], rows=[row])
        diag=compare_search(trace(8), trace(9))
        self.assertEqual(diag["counts"]["selected_text_exact"],1)
        self.assertEqual(diag["counts"]["unmatched_v_score_inputs"],2)
        self.assertEqual(diag["equal_input_v_scores"],0)

    def test_verdict_bypass_is_bounded_by_ordinary_progress(self):
        gate = VerdictAdmission()
        queue = {"own":0,"other":0}
        for blocking,candidates,inflight in ((False,2,queue),(True,0,queue),(True,5,queue),(True,2,{"own":0})):
            with gate.request(blocking,candidates,inflight) as priority:
                self.assertEqual(priority,0)
        with self.assertRaises(TimeoutError):
            with gate.request(True,2,queue) as priority:
                self.assertEqual(priority,-1)
                with gate.request(True,2,queue) as nested:
                    self.assertEqual(nested,0)
                raise TimeoutError()
        self.assertFalse(gate.active)
        with gate.request(True,2,queue) as priority:
            self.assertEqual(priority,0)
        gate.ordinary_completed += 1
        with gate.request(True,2,queue) as priority:
            self.assertEqual(priority,-1)

    def test_dag_waits_for_the_slowest_parent(self):
        nodes={"g":((),"g",10.),"v":((),"v",1.),"next":(("g","v"),"v",3.)}
        self.assertEqual(run_graphs([nodes], [0.], {"g":1,"v":1}),[13.])
        edges_open=dict(nodes,next=(("v",),"v",3.))
        self.assertEqual(run_graphs([edges_open], [0.], {"g":1,"v":1}),[10.])

    def test_decode_probe_retains_distinct_whole_blocks_and_one_token(self):
        source=[dict(status="OK",generations=[dict(prompt=[i]*140)]) for i in range(32)]
        out=pools(source,"d")
        self.assertEqual(set(out),{"129"})
        self.assertEqual(len({x[:128] for x in out["129"]}),32)
        self.assertTrue(all(len(x)==129 for x in out["129"]))

    def test_barrier_intervention_does_not_delete_v(self):
        def item(id,*parents,phase="controller"):
            return dict(id=id,parents=list(parents),phase=phase)
        source={"dag":[item("arrival"),item("g0","arrival",phase="generation"),
                       item("v0","g0",phase="verification"),item("s0","v0"),
                       item("g1","s0","g0",phase="generation"),item("answer","g1")]}
        a,b=recipe(source,"blocking"),recipe(source,"unblocked")
        self.assertEqual(list(a),list(b))
        self.assertEqual(a["v0"],b["v0"])
        self.assertEqual(b["s0"]["parents"],["g0"])
        self.assertEqual(b["g1"]["parents"],["s0","g0"])
        source["dag"].insert(-1,item("v1","g1",phase="verification"))
        only=recipe(source,"g-overlap-only")
        self.assertEqual(only["s0"]["parents"],["g0"])
        self.assertEqual(only["v1"]["parents"],["g1","v0"])

    def test_alternate_barrier_retains_odd_rounds(self):
        dag=[dict(id="g0",parents=[],phase="generation"),
             dict(id="v0",parents=["g0"],phase="verification"),
             dict(id="s0",parents=["v0"],phase="controller",round=0),
             dict(id="g1",parents=["s0"],phase="generation"),
             dict(id="v1",parents=["g1"],phase="verification"),
             dict(id="s1",parents=["v1"],phase="controller",round=1)]
        out=recipe(dict(dag=dag),"alternate")
        self.assertEqual(out["s0"]["parents"],["g0"])
        self.assertEqual(out["s1"]["parents"],["v1"])
        self.assertEqual(out["v1"],dag[4])

    def test_held_model_does_not_read_measured_target(self):
        row=dict(layout="p,d,v",qps=2.5,verified_gp=.2,final_p95_ms=30)
        desc=dict(p=.04,d=2.,v=.55,v_calls=7,blocks=6,p_d_calls=12)
        for level in (0,1,2,3,4,6,7):
            self.assertEqual(features(row,desc,level),
                             features(dict(row,verified_gp=8.,final_p95_ms=1),desc,level))
        self.assertEqual(features(row,desc,3),features(row,dict(desc,blocks=0),3))
        self.assertNotEqual(features(row,desc,4),features(row,dict(desc,blocks=0),4))
        self.assertNotEqual(features(row,desc,6),features(row,dict(desc,blocks=0),6))
        self.assertEqual(features(row,desc,7),features(row,dict(desc,blocks=0),7))
        self.assertNotEqual(features(row,desc,7),
                            features(dict(row,prompt_counts_before=[dict(role="p",prompt_tokens=0)]),desc,7))
        self.assertEqual(len(triinfer_style([row],desc)),1)

    def test_capacity_rank_only_uses_passed_calibration_rate(self):
        a=dict(layout="pd,pd,v",decode_rate=0.,verified_gp=0.)
        b=dict(layout="p,d,v",decode_rate=1.,verified_gp=1.)
        ref=dict(p=.04,d=2.,v=.55)
        rows=[dict(a,qps=.65,decode_rate=.97,verified_gp=.4),
              dict(b,qps=.65,decode_rate=.98,verified_gp=.5),
              dict(b,qps=.65,decode_rate=.91,verified_gp=.3),
              dict(b,qps=1.5,decode_rate=.97,verified_gp=.6)]
        order, anchors=capacity_replay([a,b],rows,.65,ref)
        self.assertEqual(order[0],a["layout"])
        self.assertTrue(anchors[a["layout"]]["covered"])
        self.assertFalse(anchors[b["layout"]]["covered"])
        self.assertEqual(anchors[b["layout"]]["maximum_passing_observed_rate"],1.5)
        self.assertFalse(any(d["covered"] for d in capacity_replay([a,b],rows,2.5,ref)[1].values()))

    def test_zero_completions_exclude_a_layout_from_start_level_gate(self):
        a=dict(layout="pd,pd,v",final_p95_ms=10.,verified_gp=.4,decode_rate=1.,server_started_epoch=8.)
        b=dict(a,final_p95_ms=None,verified_gp=0.,decode_rate=0.,server_started_epoch=9.)
        row,=unique_layouts([a,b])
        self.assertEqual(row["final_p95_ms"],10.)
        self.assertEqual(row["n_starts"],2)
        self.assertFalse(row["eligible"])

    def test_feedback_ancestry_ignores_terminal_verifier(self):
        def event(i,phase,*parents):
            return dict(id=i,phase=phase,parents=parents)
        dag=[event("g0","generation"),event("v0","verification","g0"),
             event("s0","controller","v0"),event("g1","generation","s0"),
             event("v1","verification","g1"),event("a0","controller","v1")]
        self.assertIn("v0",generator_descendants(dag))
        self.assertNotIn("v1",generator_descendants(dag))

    def test_replay_fingerprint_detects_shape_and_group_changes(self):
        g=[dict(prompt=[1],input_tokens=1,output_lengths=[4]),
           dict(prompt=[2],input_tokens=1,output_lengths=[6])]
        v=[dict(inputs=[[3],[4,5]],num_inputs=2,input_tokens=[1,2],step_counts=[1,2]),
           dict(inputs=[[6]],num_inputs=1,input_tokens=[1],step_counts=[1])]
        one=exact_work([dict(generations=g,verifications=v)])
        self.assertEqual(one,exact_work([dict(generations=g[::-1],verifications=v[::-1])]))
        g[0]["output_lengths"],g[1]["output_lengths"]=g[1]["output_lengths"],g[0]["output_lengths"]
        two=exact_work([dict(generations=g,verifications=v)])
        self.assertEqual(one["d_tokens"],two["d_tokens"])
        self.assertNotEqual(one["generator_shape_hash"],two["generator_shape_hash"])

    def test_feedback_priority_blocks_elevation_after_ordinary_aging(self):
        self.assertEqual(choose_feedback_priority(True,True,{"x":(4.,False)},6.),(-1,2.,1))
        self.assertEqual(choose_feedback_priority(True,True,{"x":(0.,False)},8.),(0,8.,1))
        self.assertEqual(choose_feedback_priority(True,True,{"x":(0.,True)},1.),(0,0.,0))
        self.assertEqual(choose_feedback_priority(True,False,{},1.),(0,0.,0))

    def test_native_histogram_bounds_do_not_impute_missing_tail(self):
        self.assertEqual(p95_bounds({.1:10.,.2:20.,float("inf"):20.}),[100.,200.])
        self.assertEqual(p95_bounds({.1:10.,float("inf"):20.}),[100.,None])
        self.assertIsNone(p95_bounds(None))

    def test_v_binding_uses_physical_gpu_order(self):
        self.assertEqual(v_route(dict(layout="pv,dv,v",gpus="1,0,2",v_pinned=0)),"dv")
        self.assertEqual(v_route(dict(layout="pv,dv,v",gpus="1,0,2",v_pinned=1)),"pv")

    def test_science_grade_requires_an_answer(self):
        row=dict(task="gpqa",answer="A")
        self.assertTrue(grade("The final answer is \\boxed{A}.",row,False)[1])
        self.assertFalse(grade("Maybe A or B",row,False)[1])

    def test_llama_boundary(self):
        self.assertEqual(llemma_steps("Step 1: X ки\nStep 2: Y ки"),["X","Y"])

    def test_verifier_no_decision_is_not_zero_score(self):
        c=dict(text="No label",logprobs=dict(tokens=["token_id:19"],top_logprobs=[{}]))
        self.assertEqual(think_score(c,21,22),(-1.,0,[]))

    def test_verdict_uses_the_exact_critique_token_ids(self):
        tok=SimpleNamespace(encode=lambda *_args,**_kw:[1,2,3])
        self.assertEqual(verdict_prompts(tok,[[8],[9]],[dict(token_ids=[7]),dict(token_ids=[1,2,3])],9),
                         [[8,7,1,2,3],[9,1,2,3]])
        with self.assertRaises(ValueError):
            verdict_prompts(tok,[[8]],[dict(token_ids=[7])],5)

    def test_overlay_counts_both_allocations(self):
        g=dict(lanes=[dict(role="agg",index=0,gpu=[0],uuids=["x"],pid=55),
                      dict(role="v",index=1,gpu=[3],uuids=["z"],pid=56)],
               requested_gpus=[0,3],active_gpu_processes=[])
        v=dict(lanes=[dict(role="v",index=1,gpu=[4],uuids=["y"],pid=57)],requested_gpus=[4],
               active_gpu_processes=[])
        x=overlay(g,v)
        self.assertEqual(x["requested_gpus"],[0,4])
        self.assertEqual(x["resident_reservation_gpus"],[0,3,4])

    def test_code_judge_has_no_host_home_or_capability(self):
        code="import os\nprint(os.path.exists('/home/esjung'))\nprint(int(open('/proc/self/status').read().split('CapEff:')[1].splitlines()[0],16))"
        ok,value,_=run_case(code,"")
        self.assertTrue(ok)
        self.assertEqual(value,"False\n0\n")


class AdmissionContract(unittest.IsolatedAsyncioTestCase):
    async def test_frozen_think_counts_both_passes(self):
        submitted=[]
        class Response:
            status=200
            async def __aenter__(self):
                return self
            async def __aexit__(self,*_):
                return None
            async def read(self):
                return json.dumps({"usage":{"completion_tokens":self.n}}).encode()
        class Client:
            def post(self,url,json):
                response=Response()
                response.n=json["max_tokens"]
                submitted.append((url,json))
                return response
        lane=dict(index=0,gpu=[0],url="http://unused")
        s=SimpleNamespace(http=Client(),v=[lane],active=defaultdict(int),choose=lambda *_:lane)
        out=dict(tag="pair",dag=[],verifications=[])
        item=dict(id="v0",parents=["g0"],round=0,branches=["g0.0","g0.1"],
                  inputs=[[1],[2]],step_counts=[1,1],
                  v_verdict_inputs=[[1,3],[2,4]],v_critique_output_lengths=[3,5],
                  v_verdict_allowed_ids=[9,10])
        await frozen_think(s,out,item,0)
        event,=out["verifications"]
        self.assertEqual(event["v_output_tokens"],10)
        self.assertEqual(event["v_physical_http_calls"],4)
        self.assertEqual([p["max_tokens"] for _,p in submitted],[3,5,1,1])
        self.assertEqual([p["prompt"] for _,p in submitted],[[1],[2],[1,3],[2,4]])
        self.assertEqual(submitted[-1][1]["allowed_token_ids"],[9,10])
        self.assertEqual(s.active[0],0)

    async def test_gate_is_local_and_eventually_dispatches(self):
        search=object.__new__(Search)
        search.a=SimpleNamespace(v_defer_d_active_ms=3)
        search.d=[dict(gpu=[3],index=7)]
        search.active={7:2}
        trace={}
        await search.wait_before_colocated_v({"gpu":[4]},trace)
        self.assertEqual(trace,{})
        await search.wait_before_colocated_v({"gpu":[3]},trace)
        self.assertEqual(trace["v_gate_d_streams_at_entry"],2)
        self.assertTrue(trace["v_gate_dispatched_while_d_active"])
        self.assertGreaterEqual(trace["v_gate_wait_ms"],2.5)


class VerdictWireContract(unittest.IsolatedAsyncioTestCase):
    async def test_priority_only_changes_the_second_native_request(self):
        class Tokenizer:
            def encode(self,text,**_):
                return [3] if text==" Yes" else [4] if text==" No" else [22,23]

        class Reply:
            status=200
            def __init__(self,body):
                self.body=body
            async def __aenter__(self):
                return self
            async def __aexit__(self,*exc):
                return False
            async def read(self):
                return json.dumps(self.body).encode()

        class HTTP:
            def __init__(self):
                self.requests=[]
            def post(self,_url,*,json):
                self.requests.append(json)
                choice=dict(index=0,text="correct",token_ids=[8,9],finish_reason="stop")
                if len(self.requests)==1:
                    return Reply(dict(choices=[choice],usage=dict(completion_tokens=2)))
                choice["logprobs"]=dict(tokens=["token_id:3"],top_logprobs=[{"token_id:3":-.1,"token_id:4":-.8}])
                return Reply(dict(choices=[choice],usage=dict(completion_tokens=1)))

        http=HTTP()
        trace=dict(blocking=True,v_cache_salt="test")
        settings=SimpleNamespace(verifier="think",think_forced_decision=True,v_context=128,v_max_tokens=64)
        result=await verify_other(http,{"url":"http://localhost"},Tokenizer(),{},["step"],trace,settings,
                                  dict(inputs=[[1,2]]),verdict_gate=(VerdictAdmission(),{"own":0,"other":0}))
        first,second=http.requests
        self.assertGreater(result[0],.5)
        self.assertNotIn("priority",first)
        self.assertEqual(second["priority"],-1)
        self.assertEqual(second["max_tokens"],1)
        self.assertEqual((first["cache_salt"],second["cache_salt"]),("test","test"))
        self.assertEqual(second["prompt"],[[1,2,8,9,22,23]])


if __name__=="__main__":
    unittest.main()
