"""Attach an optional, scoped observer only to owned Native worker processes."""

import os
from pathlib import Path

from ..pdv_feedback_aware_placement import launch as prior


def main():
    observer=Path(os.environ["PDVI_ACTIVITY_LIBRARY"]).resolve(strict=True)
    capture=Path(os.environ["PDVI_ACTIVITY_ROOT"]).resolve(strict=True)
    original=prior.verifier_command

    def attach(args,port,gpu,role):
        return ["env",f"LD_PRELOAD={observer}",f"PDVI_CUPTI_DIR={capture}",
                f"PDVI_CUPTI_SWITCH={capture/'enabled'}",f"PDVI_CUPTI_GPU={gpu}",
                f"PDVI_CUPTI_ROLE={role}",*original(args,port,gpu,role)]

    prior.verifier_command=attach
    prior.main()


if __name__=="__main__":
    main()
