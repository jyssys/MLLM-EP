"""Run the unchanged Phase XIII launcher with an explicit Hugging Face cache."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_motivation_discovery import config
from ..sd_pdv_phase13 import serve
from .assets import check_model, check_packages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hub-cache", type=Path, required=True)
    p.add_argument("serve_args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    args = a.serve_args
    if args[:1] != ["--"]:
        p.error("After --, pass the original Phase XIII options, including --method.")

    def required_value(flag):
        if flag in args:
            i = args.index(flag) + 1
            if i < len(args) and not args[i].startswith("--"):
                return args[i]
        p.error(f"Set {flag} in the Phase XIII options.")

    method = required_value("--method")
    if method not in ("ar", "eagle3", "dflash"):
        p.error("Select ar, eagle3, or dflash.")
    for flag in ("--out", "--pools", "--cache"):
        if not Path(required_value(flag)).is_absolute():
            p.error(f"Set {flag} to an absolute path.")
    hub = a.hub_cache.resolve()
    check_packages()
    check_model(hub, "target")
    if method != "ar":
        check_model(hub, method)

    repo = str(Path(__file__).resolve().parents[2])
    env = dict(PYTHONPATH=os.pathsep.join(filter(None, (repo, os.environ.get("PYTHONPATH")))),
               HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    with (patch.object(config, "HUB", hub), patch.dict(os.environ, env),
          patch.object(sys, "argv", [sys.argv[0], *args[1:]])):
        serve.main()


if __name__ == "__main__":
    main()
