import unittest

import torch

from .analysis import match_device_edges, packed_frame, slo_met
from .matrix import argv
from .worker import StagedEmbedding, bonus_ids


class DFlashInputTest(unittest.TestCase):
    def test_raw_request_slot_convention_and_no_broadcast(self):
        ids=torch.tensor([7,1,6],dtype=torch.int32)
        sampled=torch.tensor([0,2,0],dtype=torch.int32)
        last=torch.arange(8,dtype=torch.int64).reshape(8,1)+51
        lookahead=torch.arange(16,dtype=torch.int32).reshape(2,8)+100
        actual=bonus_ids(ids,sampled,last,lookahead)
        self.assertEqual(actual.tolist(),[107,52,106])
        self.assertEqual(actual.dtype,torch.int32)

    def test_staged_query_has_no_resident_embedding_parameter(self):
        mask = torch.tensor([[13,9]],dtype=torch.bfloat16)
        state = StagedEmbedding(mask,12,4)
        state.stage(torch.tensor([[1,2],[3,4]],dtype=torch.bfloat16))
        self.assertEqual(list(state.parameters()),[])
        self.assertEqual(state(torch.arange(8)).tolist(),[[1,2],[13,9],[13,9],[13,9],
                                                           [3,4],[13,9],[13,9],[13,9]])


class AccountingTest(unittest.TestCase):
    def test_nonduplicated_payload_and_batch_padding(self):
        f=dict(ids=["a","b"],tokens=[5,2],prefill=[True,False],packed_bytes=182,proposal_bytes=16,
               fields=dict(aux0=dict(bytes=80,shape=[8,5]),embedding_bonus=dict(bytes=32,shape=[2,8]),
                           input_ids=dict(bytes=28,shape=[7])))
        a,b=(packed_frame(f,i) for i in range(2))
        self.assertEqual(a["initial_features"],50)
        self.assertEqual(b["repeated_features"],20)
        self.assertEqual(a["embedding_vectors"]+b["embedding_vectors"],32)
        self.assertEqual(a["control"]+b["control"],80)
        self.assertEqual(sum(s[k] for s in (a,b) for k in
                             ("initial_features","repeated_features","embedding_vectors","control",
                              "proposals")),198)

    def test_adjacent_gpu_edges_do_not_double_count_overlap(self):
        marks=[dict(kind="MIX",start=0,end=8,position=0,prefill=True),
               dict(kind="D_MIX",start=11,end=20),
               dict(kind="V",start=24,end=31,position=10,prefill=False),
               dict(kind="D",start=33,end=35),
               dict(kind="V",start=39,end=43,position=11,prefill=False)]
        edges,cycles=match_device_edges(marks)
        self.assertEqual(edges,dict(initial_p_to_d=[(8,11)],v_to_d=[(31,33)],
                                    d_to_v=[(20,24),(35,39)]))
        self.assertEqual(len(cycles),2)

    def test_reserved_slo_requires_completion_and_observed_gaps(self):
        row=dict(status="OK",sse_done=True,finish_reason="stop",expected_output_tokens=512)
        self.assertTrue(slo_met(row,1900,9,4500,80,streaming=True))
        self.assertFalse(slo_met(row,1900,9,4500,None,streaming=True))
        self.assertFalse(slo_met(row|dict(sse_done=False),1900,9,4500,80,streaming=True))
        self.assertFalse(slo_met(row,1900,11,4500,80,streaming=True))
        self.assertTrue(slo_met(row,1900,11,4500,80,streaming=False))

    def test_k_dependent_staging_uses_separate_compile_cache(self):
        common=dict(bank="/tmp/i1k_o1024.confirm.json",split="confirm",workload="i1k_o1024",
                    qps=1.25,method="dflash",n=40,warm=8,offset=0,seed=903316,context=18432)
        k7=argv(common|dict(k=7),"c","4,5",28104,"scope","off")
        k15=argv(common|dict(k=15),"c","4,5",28104,"scope","off")
        self.assertNotEqual(k7[k7.index("--cache")+1],k15[k15.index("--cache")+1])


if __name__=="__main__":
    unittest.main()
