"""Reuse vLLM worker commands and the measured Native Search client."""

from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_uncertainty_aware_placement import prefix_suite
from . import client


def call(case, ready, job, args):
    cmd = prefix_suite.client_call(case, ready, job, args)
    cmd[3] = __package__+".client"
    return cmd


def run(args):
    prefix_suite.run(args)
    files = (Path(__file__), Path(client.__file__))
    save(args.root/"static_sources.json",{p.name:sha(p) for p in files})


def main():
    legacy = prefix_suite.legacy
    legacy.dense.native.client_call = call
    legacy.dense.native.run_suite = run
    legacy.dense.run.prior.parser = client.parser
    legacy.dense.native.main()


if __name__ == "__main__":
    main()
