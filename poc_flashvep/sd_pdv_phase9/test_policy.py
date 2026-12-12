"""Check the decision rules without importing a GPU runtime."""

import unittest

from .policy import Config, Cost, MS, RequestState, decide


class PolicyTest(unittest.TestCase):
    def make_request(self):
        state = RequestState(1)
        state.commit(10 * MS, 1, 0, 0, 150)
        state.commit(30 * MS, 5, 15, 4, 150)
        return state

    def decision(self, mode, now=44, state=None, age=100, waiting=2, no_prefill=0):
        state = state or self.make_request()
        return decide(Config(mode=mode), Cost(), now * MS, 8192,
                      [("r", state, 8192, 16)], age, waiting, no_prefill, 15)

    def test_commit_and_acceptance_are_distinct(self):
        state = self.make_request()
        self.assertEqual((state.committed, state.rounds, state.accepted), (6, 1, 4))
        self.assertEqual(state.progress, 5)
        self.assertEqual(state.positive_gaps, 1)
        self.assertEqual(state.late_gaps, 0)

    def test_k_and_progress_change_an_actual_prefill_choice(self):
        # The last committed burst is close enough to the sustained target
        # that the SD-aware plan permits more useful prompt work.
        state = RequestState(1)
        state.commit(10 * MS, 1, 0, 0, 150)
        spec = self.decision("sass", now=28, state=state)
        generic = self.decision("aggregate", now=28, state=state)
        self.assertGreater(spec.by_request["r"][2], 1)
        self.assertGreater(spec.prefill, generic.prefill)
        self.assertEqual(spec.global_tokens, generic.global_tokens)

    def test_high_progress_cannot_extend_the_burst_deadline(self):
        a = self.decision("sass", now=179)
        b = self.decision("no_progress", now=179)
        self.assertEqual(a.slack_ms, 1.)
        self.assertEqual(a.prefill, 0)
        self.assertEqual(a.prefill, b.prefill)

    def test_prefill_aging_protects_a_ready_prompt(self):
        choice = self.decision("sass", now=200, age=810, no_prefill=7)
        self.assertEqual(choice.prefill, 512)
        self.assertEqual(choice.reason, "prefill-aging-guard")

    def test_separation_keeps_prompt_service(self):
        self.assertEqual(self.decision("separate").prefill, 0)
        self.assertEqual(self.decision("separate", age=810).reason, "prompt-only-guard")

    def test_ablations_keep_the_actuators_separate(self):
        self.assertEqual(self.decision("no_adaptive").prefill, 8192)
        self.assertFalse(self.decision("no_priority").priority)
        global_only = self.decision("global", now=180)
        pure_prefill = self.decision("sass", now=180)
        self.assertEqual(global_only.prefill, 8192)
        self.assertLess(global_only.global_tokens, pure_prefill.global_tokens)

    def test_cost_observation_is_positioned_as_host_time(self):
        predictor = Cost()
        predictor.observe(24., 0, 8, 8192)
        self.assertEqual(predictor.estimate(8, 8192, 100, False), 24.)
        predictor.observe(40., 1024, 8, 8192)
        self.assertGreater(predictor.prefill_slope, .014)


if __name__ == "__main__":
    unittest.main()
