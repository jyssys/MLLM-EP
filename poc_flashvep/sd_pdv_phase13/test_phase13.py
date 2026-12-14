"""Small CPU checks for the research gate and the clipped frontier."""

import unittest

from ..sd_pdv_phase7.common import fingerprint
from .analysis import compare, qualification, satisfies
from .boundary import committed_descriptor
from .heldout import check_cohort


def row(identity='a', token=22):
    return dict(id=identity,prompt_sha256='test',expected_output_tokens=2,
                status='OK',output_ids=[10,token],scheduled=0,done=.05,sent=.0,
                token_times=[.04,.045],p_send=.0,p_ready=.03,emitter_send=.03)


class AccountingTest(unittest.TestCase):
    def test_complete_reference_pair(self):
        reference=dict(rows=[row(),row('b')])
        token_change=dict(rows=[row(),row('b',23)])
        self.assertTrue(compare(reference, reference)['passed'])
        self.assertFalse(compare(reference, token_change)['passed'])
        self.assertFalse(compare(reference, dict(rows=[row()]))['passed'])
        different_finish=dict(rows=[row() | {'finish_reason':'stop'},row('b')])
        self.assertFalse(compare(reference,different_finish)['passed'])

    def test_observer_uses_both_cleans(self):
        clean=dict(rows=[row()],zero=0,summary=True)
        slow=dict(rows=[row() | dict(token_times=[.045,.05])],zero=0,summary=True)
        self.assertTrue(qualification([clean,clean,clean])['passed'])
        self.assertFalse(qualification([clean,slow,clean])['passed'])
        self.assertFalse(qualification([clean,clean,slow])['passed'])

    def test_frontier_clips_only_local_copy(self):
        original=dict(remote_num_tokens=35,remote_block_ids=[[2,3,4,5]])
        clipped=committed_descriptor(original,prompt_len=31,prefix_len=2)
        self.assertEqual(clipped['remote_num_tokens'],32)
        self.assertEqual(clipped['remote_block_ids'],[[2,3]])
        self.assertEqual(original['remote_block_ids'],[[2,3,4,5]])

    def test_reject_unavailable_or_hybrid_state(self):
        with self.assertRaises(ValueError):
            committed_descriptor(dict(remote_num_tokens=31,remote_block_ids=[[1,2]]),31,2)
        with self.assertRaises(ValueError):
            committed_descriptor(dict(remote_num_tokens=31,remote_block_ids=[[1,2],[3,4]]),30,2)

    def test_heldout_rejects_arrival_shift(self):
        r=[row(),row('b') | {'scheduled':.5}]
        x=dict(qps=2.,split='phase13hold',arrival='constant',arrival_seed=42,rows=r)
        lock=dict(n=2,arrival_seed=42,prompt_order_sha256=fingerprint(['test','test']))
        check_cohort(x,2.,lock)
        r[1]['scheduled']=.51
        with self.assertRaises(ValueError):
            check_cohort(x,2.,lock)

    def test_primary_does_not_pass_an_undefined_gap(self):
        m=dict(ttft_ms=40,tpot_ms=5,e2e_ms=50,positive_delivery_gaps_ms=[])
        self.assertFalse(satisfies(row(),m,2000,10,100))
        self.assertTrue(satisfies(row(),m|{'positive_delivery_gaps_ms':[5]},2000,10,100))


if __name__=='__main__':
    unittest.main()
