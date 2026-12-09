import unittest

import numpy as np
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
)

from .activity import intersects, merge, span
from .confirmation import rank
from .placement import device_descriptors, split_cache_layout


class LayoutTest(unittest.TestCase):
    def setUp(self):
        spec=FullAttentionSpec(block_size=16,num_kv_heads=8,head_size=128,
                               dtype=torch.bfloat16)
        page=spec.page_size_bytes
        self.config=KVCacheConfig(
            num_blocks=20,
            kv_cache_tensors=[KVCacheTensor(size=page*20*3,layers=["p0","v1","draft"],
                                           layer_stride=page*20,block_stride=page)],
            kv_cache_groups=[KVCacheGroupSpec(["p0","v1","draft"],spec)])
        self.page=page

    def test_each_owner_keeps_same_block_index(self):
        target,draft=split_cache_layout(self.config,{"draft"})
        self.assertEqual([target.num_blocks,draft.num_blocks],[20,20])
        self.assertEqual(target.kv_cache_tensors[0].layers,["p0","v1"])
        self.assertEqual(draft.kv_cache_tensors[0].layers,["draft"])
        self.assertEqual([target.kv_cache_tensors[0].size,draft.kv_cache_tensors[0].size],
                         [self.page*40,self.page*20])
        self.assertIs(target.kv_cache_groups,draft.kv_cache_groups)

    def test_fail_closed_when_layout_is_packed(self):
        self.config.kv_cache_tensors[0].layer_stride=self.page
        with self.assertRaisesRegex(ValueError,"layer-outermost"):
            split_cache_layout(self.config,{"draft"})


class DescriptorTest(unittest.TestCase):
    class Storage:
        def __init__(self,start,size,device):
            from types import SimpleNamespace
            self.start=start
            self.size=size
            self.device=SimpleNamespace(index=device)

        def untyped_storage(self):
            return self

        def data_ptr(self):
            return self.start

        def nbytes(self):
            return self.size

    def test_descriptor_uses_actual_owner(self):
        values=[self.Storage(100,32,0),self.Storage(400,100,1)]
        descriptors=np.array([[110,12,0],[450,40,0]],dtype=np.uint64)
        self.assertEqual(device_descriptors(descriptors,values)[:,2].tolist(),[0,1])
        invalid=np.array([[125,8,0]],dtype=np.uint64)
        with self.assertRaisesRegex(RuntimeError,"outside"):
            device_descriptors(invalid,values)


class ActivityTest(unittest.TestCase):
    def test_union_and_cross_device_overlap(self):
        d=merge([np.array([[4,8],[2,7],[13,18]])])
        v=merge([np.array([[4,9],[8,14]])])
        self.assertEqual(d.tolist(),[[2,8],[13,18]])
        self.assertEqual(span(d),11)
        self.assertEqual(intersects(d,v),5)


class RankTest(unittest.TestCase):
    def test_keep_offered_loads_separate_and_exclude_bad_output(self):
        def arm(qps, layout, goodput, e2e, exact=64):
            return dict(name="run",workload="w4",qps=qps,layout=layout,goodput=goodput,
                        e2e_ms=e2e,completed=64,offered=64,tokens_exact=exact)
        rows=[arm(1,"agg",.99,600),arm(1,"pd",.98,500),arm(1,"pv_d",1.,100,63),
              arm(3,"agg",2.,600),arm(3,"pd",1.8,400)]
        self.assertEqual([(r["qps"],r["winner"]) for r in rank(rows)],[(1,"pd"),(3,"agg")])


if __name__=="__main__":
    unittest.main()
