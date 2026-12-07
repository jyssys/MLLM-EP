"""Check release clocks, not actual future work, in the hidden-demand estimate."""

import copy
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .hidden_demand import AGE, event_work, observed_prefix, potential
from .hidden_client import make_wrapper, prefix_client


class HiddenDemandTests(unittest.TestCase):
    def test_ready_and_submitted_are_distinct(self):
        r=dict(scheduled=0,done=20,generations=[],verifications=[
            dict(v_prepare=2,v_submit=6,branches=["a","b"],v_ready=9,ended=10,blocking=True)])
        x=event_work(r,4)
        self.assertEqual((x["v_ready_unsent"],x["v"],x["v_pending"]), (2,0,0))
        x=event_work(r,7)
        self.assertEqual((x["v_ready_unsent"],x["v"],x["v_pending"]), (0,2,2))
        self.assertEqual(event_work(r,11)["completed_feedback"],1)

    def test_mutating_future_leaves_does_not_change_prefix(self):
        r=dict(scheduled=0,done=20,generations=[
            dict(started=1,ended=12,emissions=[dict(d_submit=2,d_ready=12,branches=4)],
                 output_lengths=[300,330]),
            dict(started=15,ended=18,emissions=[dict(d_submit=16,d_ready=18,branches=8)])],
            verifications=[dict(v_prepare=12,v_submit=13,v_ready=14,branches=["a","b"],scores=[.1,.2])])
        t=copy.deepcopy(r)
        t["done"]=21
        t["generations"][0]["output_lengths"]=[1,2,8]
        t["generations"][1]["emissions"][0]["branches"]=500
        t["verifications"][0].update(branches=list(range(99)),scores=[.99])
        self.assertEqual(event_work(r,5),event_work(t,5))
        self.assertEqual(event_work(r,5)["d_token_done"],0)

    def test_cross_stage_debt_needs_historical_support(self):
        cfg=dict(algorithm="beam",width=8,verify_every=1,rounds=6,fanout=2)
        raw=[dict(scheduled=1,done=30,generations=[
            dict(started=2,ended=20,emissions=[dict(d_submit=3,d_ready=19,branches=2)])])]
        rows=observed_prefix(raw,settings=cfg,pair="m1",deadline=30,cut=15)
        x,s=potential(rows,{})
        self.assertEqual((sum(s.values()),x["potential_v"]),(0,0))
        key=rows[0]["shape"]
        curve=np.asarray([[i*10.,i*12.] for i,_ in enumerate(AGE)])
        x,s=potential(rows,{key:dict(curve=curve,reps=2)})
        self.assertEqual(s["exact"],1)
        self.assertGreater(x["d_blocks_potential_v"],0)
        self.assertEqual(x["v_blocks_potential_d"],0)

    def test_runtime_extension_preserves_the_registered_cap(self):
        settings=dict(algorithm="beam",width=4,verify_every=1,rounds=8,fanout=2,bon_fraction=0.)
        shape=["m1","beam",4,1,2,8]
        model=dict(mean=[0.]*31,std=[1.]*31,beta=[9.]+[0.]*31)
        bank=dict(bank=[dict(shape=shape,curve=[[i,i] for i,_ in enumerate(AGE)],reps=4)],
                  thresholds=dict(minimum_reference_coverage=.8,predict_failure=.5),
                  models={"128":{"user_dv_search":model}})
        fake=[dict(scheduled=i/2, done=i/2+1,status="OK",verified=True,final_ms=1000.)
              for i in range(129)]

        async def drive(*args):
            ds=[]
            for n in (32,64,128):
                ds.append(dict(rung=n,**prefix_client.snapshot(fake[:n],
                   zero=0.,cut=n/2,deadline=30)))
            # Compute the new snapshot again to check the cap with the same
            # state, not with a later post-drain request outcome.
            spec=dict(mode="queue",deadline_s=30,min_rung=64,max_rung=256)
            a=prefix_client.stop_rule(spec,ds)
            ds[-1]=dict(rung=128,**prefix_client.snapshot(fake[:128],
                        zero=0.,cut=64.,deadline=30))
            b=prefix_client.stop_rule(dict(spec,max_rung=128),ds)
            return dict(ext=a,cap=b)

        with patch.object(prefix_client,"serve",drive):
            wrapped=make_wrapper("search",bank,"m1")
            result=asyncio.run(wrapped(SimpleNamespace(**settings),None,None,None,None))
        self.assertEqual(result["ext"]["reason"],"EXTEND_FROZEN_RELEASE_RISK")
        self.assertEqual(result["cap"]["reason"],"REGISTERED_FIDELITY_CAP")
        self.assertTrue(result["cap"]["stop"])


if __name__=="__main__":
    unittest.main()
