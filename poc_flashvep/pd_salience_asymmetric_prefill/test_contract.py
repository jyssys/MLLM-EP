"""CPU regressions for causal geometry, request ordering and independent metrics."""
import unittest
from dataclasses import dataclass

from .analyze import timeline_checks
from .cooperative import Piece,recovered_rows,reference_work,triangular
from .model import intervals


@dataclass
class ModelShape:
    hidden=4096
    dh=128
    hq=32
    hk=8
    intermediate=12288
    layers=tuple(range(36))


class Contract(unittest.TestCase):
    def test_causal_mask_and_accounting(self):
        rows=[0,3,4,7,8,9]
        runs=intervals(rows)
        self.assertEqual(runs,[(0,1),(3,5),(7,10)])
        self.assertEqual(sum(sum(j+1 for j in range(s,e)) for s,e in runs),sum(j+1 for j in rows))
        for k in (1,128,257):
            full=reference_work(ModelShape(),4096)
            self.assertEqual(full.pairs,36*(triangular(k)+sum(i+1 for i in range(k,4096))))
        with self.assertRaises(ValueError):
            intervals([0,3,3])

    def test_recovery_uses_real_positions(self):
        pieces=[Piece(2,4,None,"span"),Piece(7,10,None,"span")]
        self.assertEqual(recovered_rows(pieces,10,0),([0,1,4,5,6,9],[9]))
        self.assertEqual(recovered_rows(pieces,10,1),(list(range(10)),[2,3,7,8,9]))
        with self.assertRaises(ValueError):
            recovered_rows([*pieces,Piece(3,5,None,"bad")],10)

    def test_online_rejects_future_and_active_decode(self):
        def e(event,rid,**other):
            return dict(event=event,id=rid,**other)
        valid=[e("arrival","a"),e("p_start","a"),e("arrival","b"),
               e("bg_start","b",ready=0),e("decode_start","a"),e("decode_end","a"),
               e("p_start","b"),e("decode_start","b"),e("decode_end","b")]
        timeline_checks(dict(timeline=valid))
        with self.assertRaises(ValueError):
            timeline_checks(dict(timeline=[*valid[:2],valid[3],valid[2],*valid[4:]]))
        with self.assertRaises(ValueError):
            timeline_checks(dict(timeline=[*valid[:3],valid[4],valid[3],*valid[5:]]))
        with self.assertRaises(ValueError):
            timeline_checks(dict(timeline=[e("arrival","a"),e("arrival","b"),e("p_start","b")]))


if __name__=="__main__":
    unittest.main()
