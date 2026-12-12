"""Regression checks for the optimizer's evidence and input partition."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from .deployment import freeze


class DeploymentTest(TestCase):
    def test_graph_diagnostics_do_not_poison_native_candidate_fit(self):
        group = dict(holdout=False,dev=True,declared_split="pressure",correctness_only=False,
                     batch_invariant=False,method="dflash",k=15,qps=6.4,workload="w6",budget=3,
                     configured_budget=8192,prefill_limit=None,attainment=.98,slo_goodput=6.,
                     ttft_ms_p95=200.,tpot_ms_p95=10.,e2e_ms_p95=2600.,
                     request_burst_p95_ms_p95=75.,output_tok_s=1200.,
                     arrival_to_drain_s=21.,arrival_window_s=20.,offered=128)
        rows = [group | dict(layout=layout,policy="native",policy_config={},
                             source=f"runs/dev_longbench_native_b8192/{layout}/00_w6_0.json")
                for layout in ("agg","2p_1dv")]
        rows += [group | dict(layout="2pv_1d",policy="prefill",prefill_limit=2048,
                               policy_config={"prior":prior}, source=path)
                 for prior,path in ((.15,"runs/dev_pv_prefill_p2048/2pv_1d/00_w6_0.json"),
                                     (.20,"runs/obs_pv_physical_after/2pv_1d/00_w6_0.json"))]
        model = dict(predictions=dict(best_effort="agg",ranking=[
            dict(layout=layout,slo_attainment=.98,estimated_drain_s=1.,
                 prediction={"ttft_ms":{"p95":200.}}) for layout in ("agg","2p_1dv")]))
        data = dict(qps=6.4,n=1280,arrival_window_s=205.,bank_sha256="fixture")
        with patch("poc_flashvep.sd_pdv_phase9.deployment.analyze",return_value=(rows,)):
            result = freeze(Path("/unused"),data,model,set())
        self.assertEqual({"agg","2p_1dv"}, {x["layout"] for x in result["rankings"]})
