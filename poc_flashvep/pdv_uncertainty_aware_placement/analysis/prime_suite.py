"""Run the existing Native suite with an extra sampler startup check."""

from pathlib import Path

from ...pdv_capacity_aware_placement import suite as legacy
from ...pdv_capacity_aware_placement.optimizer import save, sha
from .. import prefix_client, prefix_suite
from . import prime_client


def client_call(case, ready, job, args):
    command=prefix_suite.client_call(case,ready,job,args)
    if command[3]!=prefix_client.__name__:
        raise ValueError("Use the same measured Prefix Client for all layouts.")
    command[3]=prime_client.__name__
    return command


def run(args):
    prefix_suite.run(args)
    save(args.root/"primer_sources.json",{
        "prime_client.py":sha(Path(prime_client.__file__)),
        "prime_suite.py":sha(Path(__file__)),
    })


def main():
    legacy.dense.native.client_call=client_call
    legacy.dense.native.run_suite=run
    legacy.dense.run.prior.parser=prefix_client.parser
    legacy.dense.native.main()


if __name__=="__main__":
    main()
