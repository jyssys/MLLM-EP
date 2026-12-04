"""CPU tests for split geometry, dispatch budgets and run-level statistics."""
import unittest

from .analyze_native import bootstrap_start_ratio,qwen3_work
from .delivery import compute
from .fixed_workloads import make
from .http_bench import apply_mask, partial_descriptor, work_kind


class Contract(unittest.TestCase):
    def test_aligned_partial_descriptor(self):
        kv=dict(remote_num_tokens=128,remote_block_ids=[[12]])
        self.assertEqual(partial_descriptor(kv,128)["nsfi_prefix_tokens"],128)
        with self.assertRaises(RuntimeError):
            partial_descriptor(kv,127)
        with self.assertRaises(RuntimeError):
            partial_descriptor(kv,256)

    def test_clip_retains_original_positions(self):
        base=work_kind({"prompt":list(range(512))},"background")
        b=apply_mask(base,[(1,10),(95,138),(222,333)],128)
        self.assertEqual(b["vllm_xargs"],dict(nsfi_work_kind="background",
                                             nsfi_prefix_export=1,nsfi_ranges="1:10,95:128"))
        self.assertNotIn("nsfi_ranges",base["vllm_xargs"])

    def test_independent_start_rule(self):
        small=bootstrap_start_ratio([(9,10),(9,10)])
        self.assertIsNone(small["ci95"])
        self.assertEqual(bootstrap_start_ratio([(9,10)]*3)["mean_ratio"],.9)
        self.assertEqual(bootstrap_start_ratio([(9,10)]*3)["ci95"],[.9,.9])

    def test_frozen_distinct_prompts(self):
        a=make(512,16,10,2.,12,23)
        b=make(512,16,10,2.,12,23)
        self.assertEqual(a,b)
        self.assertEqual(len({r["prompt_sha256"] for r in a["rows"]}),10)
        self.assertTrue(all(r["input_tokens"]==512 for r in a["rows"]))

    def test_attention_is_not_linear(self):
        a,_=qwen3_work(8192)
        b,_=qwen3_work(16384)
        self.assertGreater(b,2*a)

    def test_delivery_uses_absolute_timestamps(self):
        row=dict(id="request",status="OK",scheduled=1.,done=1.07,
                 lanes=[dict(d_submit=1.001)],branches=[dict(times=[10.,10.,30.,60.])],
                 background=[dict(start=1.025,end=1.029)])
        sample=compute(dict(rows=[row],zero=1.,metrics_after=[],metrics_before=[]))
        self.assertAlmostEqual(sample["positive_tbt_p99_threshold_ms"],29.9)
        records={(x["gap_position"],x["overlap"]):x for x in sample["positive_tbt_host_context"]}
        self.assertEqual(records["later","background_rpc"]["max"],20.)
        self.assertEqual(records["later","neither"]["at_or_above_arm_p99"],1)


if __name__=="__main__":
    unittest.main()
