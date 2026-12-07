"""Expose the post-warm Open-loop boundary to the scoped device observer."""

import json
import os
from pathlib import Path
from time import monotonic

from ..pdv_feedback_aware_placement import run as native
from . import run


def main():
    mark=Path(os.environ["PDVI_MEASUREMENT_MARKER"])
    original=native.metric_snapshot
    calls=0
    async def meter(*args,**kwargs):
        nonlocal calls
        result=await original(*args,**kwargs)
        calls+=1
        # online.serve snapshots before warm-up, immediately after all
        # warm requests, then after measured drain. Do not sample kernels
        # in the warm-up phase to infer online GPU service demand.
        if calls==2:
            pending=mark.with_suffix(".pending.json")
            with pending.open("x") as f:
                json.dump(dict(after_warm_s=monotonic(),kind="SECOND_NATIVE_METRICS_SNAPSHOT"),f)
            pending.replace(mark)
        return result
    native.metric_snapshot=meter
    if os.environ.get("PDVI_WINDOW_ENTRY")=="public_api":
        from . import api_run

        api_run.main()
    else:
        run.main()


if __name__=="__main__":
    main()
