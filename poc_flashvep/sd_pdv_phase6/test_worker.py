"""Check the observer against the actual Native batch shape without a GPU."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu.model_runner import BatchReqState

from ..sd_pdv_phase4 import shared_draft
from .worker import NixlProbe, batch_fields, pack_probe


class BatchProbeTest(unittest.TestCase):
    def test_reads_native_batch_state_not_device_input_batch(self):
        batch=BatchReqState(["r2","r1"],np.array([3,16]),19,np.array([2,0]),
                            np.array([1,0]),np.array([64,64]),np.array([64,0]),
                            np.array([False,True]),None,True,None,False)
        sched=SimpleNamespace(scheduled_spec_decode_tokens={"r2":[7,13]})
        self.assertEqual(batch_fields(batch,sched,np.array([0,91])),
                         dict(ids=["r2","r1"],prefill=[False,True],scheduled=[3,16],
                              position=[91,0],candidates=[2,0]))

    def test_nixl_trace_accepts_an_opaque_handle(self):
        opaque=object()
        reported=[]
        sink=SimpleNamespace(on=True,emit=lambda event,**data:reported.append((event,data)))
        inner=SimpleNamespace(transfer=lambda x:x,get_xfer_telemetry=lambda x:
              SimpleNamespace(xferDuration=9.,postDuration=2.,totalBytes=16,descCount=1))
        probe=NixlProbe(inner,SimpleNamespace(_recving_transfers={"req":[opaque]}),sink)
        probe.req="req"
        self.assertIs(probe.transfer(opaque),opaque)
        probe.get_xfer_telemetry(opaque)
        self.assertEqual([r[0] for r in reported],["kv_post","kv_raw"])
        self.assertEqual([r[1]["handle"] for r in reported],[1,1])

    def test_control_observer_preserves_the_exact_packet(self):
        fields={"one":torch.arange(3,dtype=torch.int32),
                "two":torch.ones((2,4),dtype=torch.float32)}
        packet=shared_draft.pack_control(fields)
        marks=[]
        sink=SimpleNamespace(on=True,emit=lambda event,t,**info:marks.append((event,t,info)))
        with patch.object(shared_draft,"pack_control",shared_draft.pack_control):
            pack_probe(sink,SimpleNamespace(lane=0,tick=2))
            self.assertEqual(shared_draft.pack_control(fields),packet)
            event,start,info=marks[0]
            self.assertEqual(event,"pack")
            self.assertLessEqual(start,info["copy_enter"])
            self.assertLessEqual(info["copy_enter"],info["copy_return"])
            self.assertEqual(info["bytes"],len(packet[1]))
