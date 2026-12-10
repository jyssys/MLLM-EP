"""Check physical placement and NIXL port identity before allocating GPUs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .serve import isolate_draft_cache, servers, serving_ports


class PlacementTest(unittest.TestCase):
    def plan(self,layout,ids):
        args=SimpleNamespace(gpus=ids,context=18432,batch=8192,seqs=24,kv=24,
                             graph="FULL_AND_PIECEWISE",attention=None,apc=False,
                             detailed_spec=True,producer_spec=True,method="dflash",k=15,
                             profile="none",collector="callbacks",round_trace=False,
                             cache="/test-cache",runner="v2",batch_invariant=True,
                             feature_transport="required",peer_transport="packed",
                             actor_pid=1234,actor_socket="/test/shared.sock",
                             shared_transport="ipc",shared_control="fields")
        return servers(args,layout,{g:"GPU-test-"+g for g in ids},19200)

    def test_full_pdv_uses_three_unique_devices(self):
        p,d=self.plan("1p_1d_1v",["0","3","5"])
        self.assertEqual((p["role"],p["gpu"],d["role"],d["gpu"]),("p",0,"d",5))
        self.assertEqual(d["draft_physical_gpu"],3)
        self.assertNotEqual(p["url"],d["url"])
        self.assertNotEqual(p["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"],
                            d["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"])

    def test_native_scaling_does_not_add_a_hidden_device(self):
        p=self.plan("2p_2dv",["1","2","6","7"])
        self.assertEqual([x["role"] for x in p],["p","p","d","d"])
        self.assertEqual(len({x["url"] for x in p}),4)
        self.assertFalse(any("draft_physical_gpu" in x for x in p))

    def test_split_cache_names_include_both_physical_devices(self):
        a=dict(gpu=6,env=dict(VLLM_CACHE_ROOT="/test-cache"))
        b=dict(gpu=7,env=dict(VLLM_CACHE_ROOT="/test-cache"))
        isolate_draft_cache(a,7)
        isolate_draft_cache(b,6)
        self.assertEqual(a["env"]["TRITON_CACHE_DIR"],"/test-cache/remote-target6-draft7/triton")
        self.assertEqual(b["env"]["TORCHINDUCTOR_CACHE_DIR"],"/test-cache/remote-target7-draft6/inductor")

    def test_request_affinity_pool_has_each_device_in_visibility_order(self):
        target,=self.plan("1pv_2d",["2","0","3"])
        self.assertEqual(target["draft_physical_gpus"],[0,3])
        self.assertEqual(target["env"]["CUDA_VISIBLE_DEVICES"],
                         "GPU-test-2,GPU-test-0,GPU-test-3")
        self.assertEqual(target["env"]["SD4_DRAFT_LOCAL"],"1,2")
        self.assertIn("--no-async-scheduling",target["cmd"])

    def test_shared_targets_use_one_actor_without_local_draft_replication(self):
        left,right=self.plan("2pv_1d",["6","3","0"])
        self.assertEqual({w["draft_actor_pid"] for w in (left,right)},{1234})
        self.assertEqual([w["draft_actor_lane"] for w in (left,right)],[0,1])
        self.assertEqual({w["draft_uuid"] for w in (left,right)},{"GPU-test-0"})
        self.assertEqual(left["env"]["CUDA_VISIBLE_DEVICES"],"GPU-test-6")
        self.assertEqual(right["env"]["CUDA_VISIBLE_DEVICES"],"GPU-test-3")

    def test_pd_v_pool_routes_by_prefill_origin_not_verifier_ordinal(self):
        p0,p1,d=self.plan("2pd_1v",["2","1","0"])
        ports=[p["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"] for p in (p0,p1)]
        self.assertEqual(d["env"]["SD4_PD_ORIGINS"],",".join(ports))
        self.assertEqual(d["draft_physical_gpus"],[2,1])

    def test_port_retry_avoids_nixl_overlap_across_unaligned_bases(self):
        with TemporaryDirectory() as root:
            runs=Path(root)/"runs"
            runs.mkdir()
            a=SimpleNamespace(out=runs/"a",gpus=["0","1","2"])
            b=SimpleNamespace(out=runs/"b",gpus=["4","5"])
            with serving_ports(a,19000) as left:
                with serving_ports(b,left+20) as right:
                    self.assertTrue(
                        {left+x for x in (0,1,2,20,21,22,30)}.isdisjoint(
                            {right+x for x in (0,1,20,21,30)}))


if __name__=="__main__":
    unittest.main()
