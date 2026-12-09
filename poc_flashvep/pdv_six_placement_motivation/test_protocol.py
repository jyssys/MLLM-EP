import unittest

from .analyze import validate
from .prepare import table_text
from .timeline import request_spans


class SixCaseTest(unittest.TestCase):
    def row(self, layout):
        return dict(case=1,comparison="primary",placement=layout,offer_key="offer",trace_key="trace",
                    gpu_ids="0,1",offered=32,generator_revision="generator",verifier_revision="verifier",
                    requested_qps=4.)

    def test_matched_offer_and_gpu_set(self):
        p,d=self.row("P/DV"),self.row("PV/D")
        validate([p,d])
        with self.assertRaises(ValueError):
            validate([p,dict(d,gpu_ids="2,3")])
        with self.assertRaises(ValueError):
            validate([p,dict(d,offer_key="future")])

    def test_tables_keep_values_without_padding(self):
        self.assertEqual(table_text("<table><tr><td>A</td><td>1 &amp; 2</td></tr></table>"),
                         "A | 1 & 2 |")

    def test_host_time_and_gpu_mapping(self):
        trace=dict(scheduled=100.,final_ms=1000.,generations=[
            dict(id="g1",p_gpu=[0],p_submit=100.125,p_ready=100.25,d_worker=1,
                 emissions=[dict(gpu=[1],d_submit=100.25,d_ready=100.5)])],
            verifications=[dict(id="v1",v_gpu=0,v_submit=100.525,v_ready=100.75)])
        p=request_spans(trace,"PV/D")
        self.assertEqual(p["spans"],
                        [["Prefill",0,125.,250.,"g1"],["Decode",1,250.,500.,"g1"],
                         ["Verification",0,525.,750.,"v1"]])


if __name__=="__main__":
    unittest.main()
