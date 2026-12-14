"""CPU regressions for evidence attribution and the exact Greedy prefix."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from ..sd_pdv_phase7.common import write
from . import replay
from .analyze import by_mode, from_activity, replay_stats


class PhysicalJoin(TestCase):
    def test_kernel_intersection_ignores_cross_device_and_same_stream(self):
        with TemporaryDirectory() as root:
            path=Path(root)/'toy.timing.json'
            labels={1:dict(mode='C_DV',rep=0,role='D'),2:dict(mode='C_DV',rep=0,role='V')}
            write(path.with_name('toy.markers.json'),dict(labels=labels))
            with path.with_name('toy.activity.csv').open('w') as f:
                w=csv.writer(f)
                w.writerow(('type','start','end','extra','corr','stream','device','graph'))
                w.writerows([('E',0,0,1,10,0,0,0),('E',0,0,2,11,0,0,0),
                    ('K',1,6,0,10,10,0,0),('K',4,8,0,11,11,0,0),
                    ('K',5,7,0,11,10,0,0),('K',2,4,0,11,12,1,0),('Z',0,0,0,0,0,0,0)])
            totals,events,receipt=from_activity(path)
            self.assertEqual(len(events),4)
            self.assertEqual(totals['C_DV'][0]['observed_overlap_ms'],2e-6)
            self.assertFalse(totals['C_DV'][0]['valid'])
            self.assertEqual(receipt['tagged_kernels'],4)

    def test_loss_rejects_physical_proof(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'bad.timing.json'
            write(p.with_name('bad.markers.json'),dict(labels={}))
            p.with_name('bad.activity.csv').write_text('header\nZ,1,0,0,0,0,0,0\n')
            a,b,rc=from_activity(p)
            self.assertFalse(a or b)
            self.assertEqual(rc['evidence'],'HOLD_CUPTI_RECORDS')

    def test_missing_activity_preserves_timing_without_physical_claim(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'timer.timing.json'
            trials=[dict(mode=m,rep=i,prequeued=True,exact=True,makespan_ms=v,
                         offsets_ms={'D':[0.,2.],'V':[0.,5.]})
                    for i in range(12) for m,v in [('D',2.),('V',5.),('DV',7.),('VD',7.),('C_DV',6.),('C_VD',6.)]]
            write(p,dict(algorithm='dflash',k=15,priority=0,clean=trials,after=trials,profiled=[],
                         peak_allocated_bytes=0,meta={s:dict(batch=1,queries=16,input_lengths=[1024]) for s in ['D','V']}))
            r,events,_,_=replay_stats(p)
            self.assertFalse(events)
            self.assertTrue(all(not x['g0_concurrency'] and not x['numeric_10pct_candidate'] for x in r))
            self.assertGreater(r[0]['reduction_pct'],10)

    def test_skip_nonprequeued_or_inexact_trial(self):
        ok=dict(mode='D',rep=0,prequeued=True,exact=True)
        bad=dict(mode='D',rep=1,prequeued=False,exact=True)
        incorrect=dict(mode='D',rep=2,prequeued=True,exact=False)
        self.assertEqual(set(by_mode([ok,bad,incorrect])['D']),{0})


class GreedyPrefix(TestCase):
    def test_unused_pad_does_not_change_hash(self):
        import torch

        x=torch.tensor([[10,20,111],[30,222,333]])
        y=torch.tensor([[10,20,444],[30,555,666]])
        n,r=torch.tensor([2,1]),torch.tensor([1,2])
        with mock.patch.object(replay,'torch',torch,create=True):
            self.assertEqual(replay.stage_hash('V',(x,n,r)),replay.stage_hash('V',(y,n,r)))
            self.assertNotEqual(replay.stage_hash('D',(x,)),replay.stage_hash('D',(y,)))
            y[0,1]=19
            self.assertNotEqual(replay.stage_hash('V',(x,n,r)),replay.stage_hash('V',(y,n,r)))
