"""CPU contract checks for the bounded Draft mailbox and overlap evidence."""

from dataclasses import dataclass
import unittest

from .mailbox import Job, Mailbox


@dataclass
class Event:
    finished: bool = False

    def query(self):
        return self.finished


def job(*ids, ready=False):
    return Job(ids, 5, Event(ready), None, None, ())


class TestMailbox(unittest.TestCase):
    def test_publish_in_draft_stream_order(self):
        box = Mailbox(2)
        a, b = job("a"), job("b", ready=True)
        box.push(a)
        box.push(b)
        self.assertEqual(list(box.ready()), [])
        a.event.finished = True
        self.assertEqual(list(box.ready()), [a, b])
        self.assertEqual(box.pending, {})
        self.assertEqual(box.high_water, 2)

    def test_reject_duplicate_round_and_limit(self):
        box = Mailbox(2)
        box.push(job("A"))
        with self.assertRaisesRegex(RuntimeError, "two outstanding"):
            box.push(job("A", "B"))
        box.push(job("B"))
        with self.assertRaisesRegex(RuntimeError, "batch limit"):
            box.push(job("C"))

    def test_cancellation_does_not_publish_stale_state(self):
        box = Mailbox(2)
        a, b = job("A", "B"), job("A")
        box.push(a)
        self.assertIs(box.detach("A"), a)
        box.push(b)
        a.event.finished = True
        self.assertEqual(list(box.ready()), [a])
        self.assertEqual(a.live, {"B"})
        self.assertIs(box.pending["A"], b)
        self.assertEqual(box.cancelled, 1)


class TestEvidence(unittest.TestCase):
    def test_extend_repeat_without_changing_the_registered_load(self):
        from .confirm_analysis import add_extension
        lock = dict(id="w",qps=4.5,starts=[{"id":"s1"},{"id":"s2"},{"id":"long"}])
        extension = dict(id="w",qps=4.5,qualifies_in_place_of="s1",
                         starts=[{"id":"s4"}])
        result = add_extension(lock,extension)
        self.assertTrue(result["starts"][0]["source_variant"])
        self.assertEqual([r["id"] for r in result["starts"]],["s1","s2","s4","long"])
        self.assertNotIn("source_variant",lock["starts"][0])
        with self.assertRaisesRegex(ValueError,"registered setting"):
            add_extension(lock,extension | {"qps":5.0})

    def test_only_disjoint_groups_give_cross_request_evidence(self):
        from .overlap import distinct_pairs
        d = [(1, 7, {"a"}, 1, "d"), (10, 20, {"b"}, 2, "d")]
        v = [(0, 9, {"a"}, 3, "v"), (14, 19, {"c"}, 4, "v"),
             (15, 25, set(), 5, "v")]
        self.assertEqual([(l, r) for l, r, *_ in distinct_pairs(d, v)], [(14, 19)])

    def test_device_assignment_filters_conflicting_role_tags(self):
        from .overlap import physical_stage
        self.assertEqual(physical_stage("P","target","target","draft"),"P")
        self.assertEqual(physical_stage("D","draft","target","draft"),"D")
        self.assertEqual(physical_stage("V","draft","target","draft"),
                         "CROSS_DEVICE_UNCLASSIFIED")
        self.assertEqual(physical_stage("D","target","target","draft"),"D_STAGING")

    def test_bound_keeps_mixed_kernels_and_diagnostic_state(self):
        from .headroom import bound
        row = dict(source="synthetic", evidence="DIAGNOSTIC_PROFILE", method="draft_model",
                   k=5, workload="w3", layout="pv_d", qps=1, measured_seconds=3,
                   exclusive_gpu_ns=6e9,
                   stage_exclusive_ns=dict(P=1e9, D=2e9, V=1e9, MIX=1e9, UNCLASSIFIED=1e9))
        self.assertAlmostEqual(bound(row)["ideal_div_serial_service_rate"], 5/3)
        self.assertEqual(bound(row)["excluded_GPU_s"], 1)
        self.assertEqual(bound(row)["status"], "DIAGNOSTIC_PROFILE")


if __name__ == "__main__":
    unittest.main()
