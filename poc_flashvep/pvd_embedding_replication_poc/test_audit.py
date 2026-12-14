"""Check that the evidence gate cannot silently accept an unknown payload."""

import unittest

from .analyze import exact_pair,packets


def row(field='aux0',embedding_fields=0):
    return dict(phase='initial',transfer_packets=[dict(packed_bytes=32,fields=[
        dict(field=field,bytes=16,source='cuda:0',destination='cuda:1'),
        dict(field='input_ids',bytes=4,source='cuda:0',destination='cuda:1')])],
        target_feature_bytes=16,p_or_v_to_d_bytes=32,d_to_v_proposal_bytes=8,
        input_rows=1,embedding_vector_fields=embedding_fields)


class TestAudit(unittest.TestCase):
    def test_payload_closure(self):
        all_=packets([row()])[-1]
        self.assertEqual(all_['other_metadata_and_padding_bytes'],12)
        self.assertEqual(all_['p_to_d_or_v_to_d_pack_calls'],1)

    def test_reject_embedding_or_unknown_fields(self):
        for field,n in [('input_embeds',1),('unclassified',0)]:
            with self.assertRaises(ValueError):
                packets([row(field,n)])

    def test_matching_checks_full_output(self):
        t=dict(id='a',prompt_sha256='x',expected_output_tokens=2,status='OK',output_ids=[1,2])
        base=dict(rows=[t])
        self.assertTrue(exact_pair(base,base)['passed'])
        self.assertFalse(exact_pair(base,dict(rows=[t|{'output_ids':[1,3]}]))['passed'])


if __name__=='__main__':
    unittest.main()
