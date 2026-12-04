"""CPU regressions for evidence and placement contracts."""
import asyncio
import unittest
from unittest.mock import patch

from ..pd_grammar_aware_serving.legacy_trace import parse
from ..pd_grammar_aware_serving.mixed_workload import rows_for_mix
from ..pd_grammar_aware_serving.run import combine_metrics
from .aggregate import serial_ci, within_slo
from .launch import make_plan
from .verify import PoolerCoalescer


class Regression(unittest.TestCase):
    def test_shared_positions(self):
        self.assertEqual(make_plan([0,1],["pv","d"]),[(0,"p"),(1,"d"),(0,"v")])
        self.assertEqual(make_plan([0,1],["p","dv"]),[(0,"p"),(1,"d"),(1,"v")])
        self.assertEqual(make_plan([0,1,2],["p","d","v"]),[(0,"p"),(1,"d"),(2,"v")])
        with self.assertRaises(ValueError):
            make_plan([1,1],["p","d"])
        with self.assertRaises(ValueError):
            make_plan([0,1],["p","v"])

    def test_slo_includes_failure(self):
        a=dict(status="OK",branches=[dict(times=[12,32,65],completion_ms=65)])
        self.assertTrue(within_slo(a))
        a["branches"][0]["times"]=[12,21,65]
        self.assertFalse(within_slo(a))
        self.assertFalse(within_slo(dict(status="FAILED",branches=[])))

    def test_actual_count_without_token_ids(self):
        a=dict(status="OK",dataset="bfcl",scheduled=10.,done=11.,schema_pass=True,branches=[
            dict(times=[10.,20.,20.,25.],finish_reason="stop",output_tokens=4,completion_ms=25.)])
        b=dict(status="FAILED",dataset="bfcl",scheduled=10.5,done=11.5,branches=[])
        ans=combine_metrics([a,b],10.)
        self.assertEqual(ans["offered"],2)
        self.assertEqual(ans["output_tokens"],4)
        self.assertEqual(ans["schema_pass"],1)
        self.assertEqual(ans["decode_pass"],1)
        self.assertNotIn("token_ids",a["branches"][0])

    def test_independent_starts(self):
        self.assertIsNone(serial_ci([.5,.5]))
        self.assertIsNone(serial_ci([.5,.5,0]))
        self.assertEqual(serial_ci([.5]*3),[.5,.5,.5])

    def test_jump_not_equal_append_count(self):
        lines=["PDV_JUMP rid=tag-run-3 prior=11 new=14",
               "PDV_FORWARD clock=12.2 mode=EXTEND requests=['tag-run-3'] lengths=[4]",
               "PDV_FORWARD clock=12.3 mode=DECODE requests=['tag-run-3'] lengths=[1]"]
        r=parse(lines)
        self.assertEqual(r["completed_jumps"][0]["net_tokens"],3)
        self.assertEqual(r["append_batches"][0]["input_rows"],4)
        self.assertEqual(r["batches"]["DECODE"],1)
        self.assertEqual(dict(r["accepted_without_observed_reentry"]),{})

    def test_split_reproducible_and_each_stratum(self):
        s=[dict(id=str(i),dataset="b",split=str(i%4)) for i in range(8)]
        q=[dict(id="q"+str(i),task="gsm8k",question=str(i),answer=str(i)) for i in range(8)]
        x=rows_for_mix(s,q,2,7)
        self.assertEqual(x,rows_for_mix(s,q,2,7))
        self.assertEqual(len(x),8)
        self.assertEqual({r["split"] for r in x if r["dataset"]=="b"},set(map(str,range(4))))
        self.assertEqual(len({r["id"] for r in x}),8)

    def test_coalescing_preserves_per_request_scores(self):
        calls=[]
        async def mock_score(http,lane,inputs,counts,trace):
            calls.append((inputs,counts))
            trace.update(v_submit=1.,v_headers=2.,v_ready=2.,server_id="v-1",verifier_index=0)
            return [[ids[0]]*n for ids,n in zip(inputs,counts,strict=True)]
        async def execute():
            q=PoolerCoalescer(None,{"index":0},4,200)
            l,r={},{}
            left,right=await asyncio.gather(q.request([[4,5]],[1],l),q.request([[9,10]],[2],r))
            return left,right,l,r
        with patch("poc_flashvep.pd_verification_disaggregation.verify.score",mock_score):
            l,r,trace_l,trace_r=asyncio.run(execute())
        self.assertEqual(calls,[([[4,5],[9,10]],[1,2])])
        self.assertEqual(l,[[4]])
        self.assertEqual(r,[[9,9]])
        self.assertEqual(trace_l["server_id"],trace_r["server_id"])


if __name__=="__main__":
    unittest.main()
