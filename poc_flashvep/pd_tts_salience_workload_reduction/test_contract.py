"""CPU tests for the experiment's accounting and dependency contracts."""
import unittest
from collections import defaultdict

from .adaptive import choices, select
from .bench import remote_params, scatter_plan, summarize
from .profile_b import complement, overlap, union
from .quality import final_answer, qa_pair
from .salience import choose, reserved_cache
from .serve import profile_descendant
from .statistics_a import observation_rows
from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from unittest.mock import patch
from types import SimpleNamespace


class ContractTests(unittest.TestCase):
    def test_remote_descriptor_must_be_live_and_nonempty(self):
        with self.assertRaises(RuntimeError):
            remote_params({"kv_transfer_params":{"do_remote_prefill":True,"remote_block_ids":[]}})
        valid={"do_remote_prefill":True,"remote_block_ids":{"g":[13,78]}}
        self.assertEqual(remote_params({"kv_transfer_params":valid}),valid)

    def test_scatter_preserves_branch_budget(self):
        lanes=[dict(index=i) for i in range(4)]
        load=defaultdict(int,{0:8,1:4,2:1,3:0})
        work=scatter_plan(load,lanes,8,3,"least",0)
        self.assertEqual([(l["index"],n) for l,n in work],[(3,3),(2,3),(1,2)])

    def test_all_offered_denominator_and_positive_delivery_gaps(self):
        branch=dict(token_ids=[1,2,3],times=[5000,5000,5034],finish_reason="stop",completion_ms=5034)
        rows=[dict(status="OK",branches=[branch],scheduled=0,done=5.034),
              dict(status="FAILED",scheduled=1,done=6)]
        metrics=summarize(rows,0)
        self.assertEqual((metrics["offered"],metrics["completed"],metrics["decode_pass"],metrics["joint_pass"]),
                         (2,1,1,1))
        self.assertEqual(metrics["tbt_ms"]["p99"],34)
        self.assertEqual(metrics["joint_output_tok_s"],3/6)
        branch["times"][-1]+=1
        self.assertEqual(summarize(rows,0)["joint_pass"],0)

    def test_context_protection_and_reconstruction(self):
        tokens=list(range(80))
        row=dict(id="q",prompt=tokens,prompt_sha256=prompt_hash(tokens),
                 context_span=[3,74],branch_seed=4,answer="NEVER READ BY RANKER")
        salience=[.02]*78+[.01,.6]
        reduced=choose(row,.5,"span",salience)
        positions=reduced["kept_original_positions"]
        self.assertEqual(len(positions),40)
        self.assertEqual(positions,sorted(set(positions)))
        self.assertEqual(positions[:3],[0,1,2])
        self.assertEqual(positions[-6:],list(range(74,80)))
        self.assertEqual(reduced["prompt"],[row["prompt"][i] for i in positions])
        self.assertEqual(reduced["prompt_sha256"],prompt_hash(reduced["prompt"]))
        options=choices(row,dict(prompt_sha256=row["prompt_sha256"],score=salience))
        self.assertEqual(select(options,.9)[0],1)
        self.assertEqual(choose(row,1,"span",salience)["prompt"],tokens)
        with self.assertRaises(ValueError):
            choices(row,dict(prompt_sha256="mismatch",score=salience))

    def test_sibling_future_is_not_visible(self):
        now=list(range(1,257))
        peer=[5*i for i in range(1,51)]
        item=dict(id="prompt",task="reason",status="OK",input_tokens=20,branches=[
            dict(index=0,times=now,completion_ms=256),
            dict(index=1,times=peer,completion_ms=250)])
        feature=next(r for r in observation_rows([item]) if r["branch"]==0 and r["step"]==64)
        self.assertEqual(feature["completed_siblings"],0)
        self.assertEqual(feature["completed_mean"],0)
        self.assertFalse(feature["eos_visible"])
        self.assertEqual(feature["remaining"],192)

    def test_shared_intervals_are_not_double_counted(self):
        merged=union([(0,7),(5,9),(10,11),(11,12),(20,22)],2,21)
        self.assertEqual(merged,[(2,9),(10,12),(20,21)])
        self.assertEqual(list(complement(merged,2,21)),[(9,10),(12,20)])
        self.assertEqual(list(overlap(merged,[(7,10),(11,20)])),[(7,9),(11,12)])

    def test_quality_final_answer_and_full_reference(self):
        self.assertIsNone(final_answer("thinking \\boxed{1}"))
        self.assertEqual(final_answer("thinking \\boxed{1}</think>\\boxed{\\frac{1}{3}}"),r"\frac{1}{3}")
        self.assertEqual(qa_pair("A blue car","blue car"),(1,1))

    def test_profiler_children_need_same_uid_and_exact_launch_ancestor(self):
        uid=91
        graph={301:dict(Uid=str(uid),PPid="205"),205:dict(Uid=str(uid),PPid="99")}
        def status(path,*args,**kwargs):
            values=graph[int(path.parent.name)]
            return "\n".join(f"{name}: {val}" for name,val in values.items())
        with patch("pathlib.Path.read_text",status), patch("os.getuid",return_value=uid):
            self.assertTrue(profile_descendant(301,99))
            graph[205]["Uid"]="4"
            self.assertFalse(profile_descendant(301,99))

    def test_reserved_prefix_does_not_expose_uninitialized_capacity(self):
        import torch
        config=SimpleNamespace(num_hidden_layers=1,use_sliding_window=False)
        cache=reserved_cache(config,4)
        a=torch.arange(12,dtype=torch.bfloat16).reshape(1,2,3,2)
        b=torch.ones(1,2,1,2,dtype=torch.bfloat16)
        k,v=cache.update(a,a+1,0)
        self.assertTrue(torch.equal(k,a))
        self.assertTrue(torch.equal(v,a+1))
        self.assertEqual(cache.get_seq_length(),3)
        k,v=cache.update(b,b+2,0)
        self.assertTrue(torch.equal(k,torch.cat([a,b],dim=-2)))
        self.assertTrue(torch.equal(v,torch.cat([a+1,b+2],dim=-2)))
        with self.assertRaises(ValueError):
            cache.update(b,b,0)


if __name__=="__main__":
    unittest.main()
