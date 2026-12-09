import unittest

from .analyze import counters, demand, greedy, sweep
from .config import ALLOWED_K, DEFAULT_K


class EvidenceTests(unittest.TestCase):
    def test_overlap_never_double_counted(self):
        self.assertEqual(sweep([(0, 10, "P"), (4, 6, "D"), (4, 5, "D"),
                                (11, 13, "V"), (13, 13, "P")]),
                         {"P": 8, "OVERLAP": 2, "V": 2})

    def test_all_stages_keep_unknown_denominator(self):
        data = demand([{"active_ns": {"P": 25, "D": 25, "D_INIT": 3, "V": 22,
                                     "MIX": 15, "UNCLASSIFIED": 10}}])
        self.assertEqual(data["kernel_union_ns"], 100)
        self.assertEqual(data["core_shares"], {"P": .25, "D": .28, "V": .22})
        self.assertEqual(data["regimes"], ["balanced"])

    def test_acceptance_prefix_distribution_is_a_difference(self):
        def snap(c):
            return [{"gpu": 0, "lines": [f"vllm:spec_decode_{k} {v}" for k, v in c.items()]}]
        data = {"k": 3, "metrics_before": snap({"num_drafts_total": 7, "num_draft_tokens_total": 21,
                "num_accepted_tokens_total": 10, 'num_accepted_tokens_per_pos_total{position="0"}': 6,
                'num_accepted_tokens_per_pos_total{position="1"}': 3,
                'num_accepted_tokens_per_pos_total{position="2"}': 1}),
                "metrics_after": snap({"num_drafts_total": 10, "num_draft_tokens_total": 30,
                "num_accepted_tokens_total": 13, 'num_accepted_tokens_per_pos_total{position="0"}': 8,
                'num_accepted_tokens_per_pos_total{position="1"}': 4,
                'num_accepted_tokens_per_pos_total{position="2"}': 1})}
        measured = counters(data)
        self.assertEqual(measured["rounds"], 3)
        self.assertEqual(measured["prefix_hist"], [1, 1, 1, 0])
        self.assertEqual(measured["acceptance"], 1 / 3)

    def test_greedy_mismatch_is_not_silently_tolerated(self):
        row = {"id": "a", "prompt_sha256": "x", "status": "OK"}
        reference = {"rows": [{**row, "output_ids": [5, 6, 7]}]}
        result = greedy({"rows": [{**row, "output_ids": [5, 8, 7]}]}, reference)
        self.assertEqual(result, {"paired": 1, "exact": 0,
                                  "first_divergences": [{"id": "a", "step": 1, "ar": [6], "tested": [8]}]})

    def test_checkpoint_block_limits(self):
        self.assertEqual(DEFAULT_K["dflash"], 15)
        self.assertNotIn(16, ALLOWED_K["dflash"])


if __name__ == "__main__":
    unittest.main()
