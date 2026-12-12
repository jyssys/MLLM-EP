"""Protect the legacy boundary and the extended accounting identities."""

import unittest

from .accounting import host_regions, matched_shapes, same_logical_request, subtract_costs
from .archive import active_overlaps
from .attribution import per_output_gap
from .correctness import comparison as reference_comparison
from .intervals import duration, intersect, partition, subtract, union
from .natural_reference import unique_natural
from .summary import MATCHED, document_ci, select_representative


class IntervalContract(unittest.TestCase):
    def test_union_merges_adjacency_and_keeps_positive_intervals(self):
        self.assertEqual(union([(19,20),(2,4),(0,2),(8,8),(7,6)]),[(0,4),(19,20)])

    def test_subtraction_handles_clip_within_and_across_intervals(self):
        self.assertEqual(subtract([(0,5),(10,20)], [(3,11),(14,15)]),
                         [(0,3),(11,14),(15,20)])

    def test_partition_gives_compute_precedence(self):
        bins=partition([(0,10)],[("verify",[(1,9)]),("tagged",[(8,10)])])
        self.assertEqual(bins,{"verify":8,"tagged":1,"unresolved":1})

    def test_extended_cost_uses_exclusive_union(self):
        l3,ini,gpu,host,gross,identified=subtract_costs(
            [(20,25),(30,37)],[(33,35)],[(0,15)],[(12,19),(22,24),(31,36)],
            [(18,22),(29,34)],[(0,10),(33,35)])
        self.assertEqual([duration(x) for x in (l3,ini,gpu,host,gross,identified)],
                         [10,5,3,3,21,17])
        self.assertEqual(duration(intersect(gpu, l3)),0)

    def test_request_identity_keeps_ordinal_but_drops_engine_namespace(self):
        a=dict(id="longbench/qmsum/69",prompt_sha256="same",
               requested_id="sd2-1797033117-287726-2-longbench/qmsum/69")
        b=dict(a,requested_id="sd2-1797033409-891919-2-longbench/qmsum/69")
        self.assertTrue(same_logical_request(a,b,2))
        self.assertFalse(same_logical_request(a,b,3))
        self.assertFalse(same_logical_request(a,dict(b,prompt_sha256="different"),2))

    def test_common_positions_do_not_imply_common_batch_shape(self):
        x={1:dict(shape=[(4,[1,1,5,5])]),2:dict(shape=[(1,[1])])}
        y={1:dict(shape=[(4,[2,2,2,2])]),2:dict(shape=[(1,[1])])}
        self.assertEqual(len(matched_shapes(x,y)),1)

    def test_sender_wait_remains_observed_blocking(self):
        call={"k":(1,9),"tx":{"prefill":[False]},"spans":[],"values":[2,8,10]}
        result=host_regions([(call,0)],{(1,9):[(3,7)]})
        self.assertEqual(result["blocking"],[(3,7)])
        self.assertEqual(result["explicit"],[])

    def test_tpot_attribution_requires_equal_output_lengths(self):
        matched={"local":{"output_tokens":11},"remote":{"output_tokens":11}}
        self.assertEqual(per_output_gap(matched, lambda _:15.),1.5)
        self.assertIsNone(per_output_gap(matched|{"local":{"output_tokens":10}},lambda _:15.))

    def test_same_tp_prefix_is_restricted_to_fixed_output(self):
        request=dict(prompt_sha256="hash",input_tokens=9,natural=False,
                     expected_output_tokens=2,output_ids=[1,2],status="OK")
        refs={("hash",9,False):[(4,(1,2,3,4),"ar")],
              ("hash",9,True):[(4,(1,2,3,4),"ar")]}
        self.assertEqual(reference_comparison(request,refs)[0],"EXACT_FIXED_CAP_PREFIX")
        self.assertEqual(reference_comparison(request|{"natural":True},refs)[0],"NO_REFERENCE")

    def test_ar_reference_deduplicates_prompt_and_cap_without_changing_eos(self):
        a=dict(prompt_sha256="x",natural=True,output_tokens=64)
        b=dict(a,prompt_sha256="y")
        self.assertEqual(unique_natural([a,b,b,dict(b,output_tokens=128)],1),
                         [a,b,dict(b,output_tokens=128)])
        with self.assertRaises(ValueError):
            unique_natural([dict(a,natural=False),b],1)

    def test_gpu_ledger_ignores_startless_attempts_and_finds_same_gpu_overlap(self):
        a=dict(scope="a",start_epoch=1,experiment_end_epoch=5,gpus="0,1")
        b=dict(scope="b",start_epoch=4,experiment_end_epoch=7,gpus="1,2")
        c=dict(scope="blocked",start_epoch=None,experiment_end_epoch=None,gpus="0,1,2")
        self.assertEqual(active_overlaps([a,b,c]),[dict(gpu=1,earlier="a",later="b",overlap_s=1)])
        self.assertFalse(active_overlaps([a,dict(b,start_epoch=5),c]))

    def test_bootstrap_requires_distinct_documents(self):
        rows=[dict(document="same",cost=30.) for _ in range(20)]
        self.assertIsNone(document_ci(rows,lambda r:r["cost"]))

    def test_diagnostic_maximum_is_not_a_confirmation_candidate(self):
        base=dict(split="screen",unique_documents=20,sustainable_scope="COMMON_SUSTAINABLE_SCREEN",
                  dv_remote_noncompute_boundary_ms_mean=60.,kv_exposed_ms_mean=30.,
                  red_share_of_generation=.10,input_tokens=8192,output_tokens=512,
                  qps=.85,k=15,method="dflash",arrival="constant",budget=2)
        valid=base|dict(run="valid",evidence=MATCHED,ratio_mean_boundary_to_kv=2.)
        unsupported=base|dict(run="diagnostic",evidence="DIAGNOSTIC",ratio_mean_boundary_to_kv=30.)
        self.assertEqual(select_representative([unsupported,valid])["winner"],"valid")


if __name__=="__main__":
    unittest.main()
