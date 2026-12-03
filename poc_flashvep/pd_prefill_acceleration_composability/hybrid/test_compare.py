import unittest

from .compare import compare, connector_deltas, first_difference
from .logprobs import compare_scores
from .apc_pd_repeat_stats import logratio_ci


class TrackAEvidenceTest(unittest.TestCase):
    def test_first_difference(self):
        self.assertIsNone(first_difference([1, 3], [1, 3]))
        self.assertEqual(first_difference([1, 3], [1, 4]), 1)
        self.assertEqual(first_difference([1], [1, 2]), 1)

    def test_connector_measurement_counts_only_d_and_subtracts_warmup(self):
        key = "vllm:nixl_bytes_transferred_sum"
        before = [{"role": "d", "lines": [f'{key}{{engine="0"}} 200']},
                  {"role": "p", "lines": [f"{key} 10000"]}]
        after = [{"role": "d", "lines": [f'{key}{{engine="0"}} 712']},
                 {"role": "p", "lines": [f"{key} 90000"]}]
        self.assertEqual(connector_deltas(dict(metrics_before=before, metrics_after=after)), {key: 512})

    def test_failed_requests_cannot_pass_token_gate(self):
        ok = dict(id="abc", status="OK", prompt_sha256="identical", output_ids=[1])
        failed = {**ok, "status": "FAILED", "output_ids": []}
        base = dict(manifest_sha256="same", metrics_before=[], metrics_after=[], summary={})
        result = compare({**base, "rows": [ok]}, {**base, "rows": [failed]})
        self.assertEqual(result["exact_greedy_requests"], 0)
        self.assertEqual(result["per_request"]["abc"]["pd_status"], "FAILED")

    def test_logprobs_exclude_diverged_history(self):
        identity = dict(id="a", prompt_sha256="identical")
        common = {"token_id:1": -0.1}
        a = {**identity, "ids": [1, 2, 3], "top": [common, {"token_id:2": -0.5, "token_id:4": -0.6}, {}]}
        d = {**identity, "ids": [1, 4, 5], "top": [common, {"token_id:2": -0.8, "token_id:4": -0.7}, {}]}
        result = compare_scores({"rows": [a]}, {"rows": [d]})
        steps = result["rows"][0]["aligned_history_scores"]
        self.assertEqual(len(steps), 2)
        self.assertAlmostEqual(steps[1]["agg_margin_at_pd_id"], 0.1)
        self.assertAlmostEqual(steps[1]["pd_margin_at_agg_id"], 0.1)

    def test_ci_requires_three_independent_values(self):
        self.assertIsNone(logratio_ci([1.0, 2.0]))
        self.assertIsNone(logratio_ci([1.0, 1.0, None]))
        self.assertEqual(logratio_ci([2.0,2.0,2.0])["ci95"], [2.0,2.0])


if __name__ == "__main__":
    unittest.main()
