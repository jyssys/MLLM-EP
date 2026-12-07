"""Reuse the current GPU budget and portfolio. Change only the release-risk check."""

import argparse
import json
import os
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from .. import portfolio, prefix_client
from . import hidden_client, hidden_demand, prefix_suite


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    declared=plan["hidden_risk"]
    calibration=Path(declared["calibration"])
    if declared["variant"] not in hidden_client.MODES or sha(calibration)!=declared["sha256"]:
        p.error("Use one predeclared risk variant and the frozen development fit.")
    if declared["source_sha256"]!={str(Path(m.__file__)):sha(Path(m.__file__))
                                  for m in (hidden_client,hidden_demand,prefix_suite,portfolio,prefix_client)}:
        p.error("The Native risk implementation changed after registration.")
    os.environ.update(PDVU_HD_VARIANT=declared["variant"],PDVU_HD_CALIBRATION=str(calibration),
                      PDVU_HD_CALIBRATION_SHA=declared["sha256"],PDVU_HD_PAIR=plan["pair"])
    # arm_window uses its module package solely to identify the child suite.
    # The policy, candidate order, cold start and costs stay in portfolio.run.
    portfolio.__package__=__package__
    portfolio.run(plan,a.out)
    save(a.out/"hidden_risk_config.json",dict(config=declared,plan_sha256=sha(a.plan)))


if __name__=="__main__":
    main()
