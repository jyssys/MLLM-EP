"""Attach the prefix client to the frozen Native Worker launcher."""

from pathlib import Path

from ..pdv_capacity_aware_placement import suite as legacy
from ..pdv_capacity_aware_placement.optimizer import save, sha
from . import prefix_client


def client_call(case, ready, job, args):
    command=legacy.client_call(case,ready,job,args)
    if "--prefix-config" in command or "--scout-rounds" in command:
        command[3]=__package__+".prefix_client"
    return command


def run(args):
    legacy.run(args)
    save(args.root/"prefix_client_sources.json",
         {"prefix_client.py":sha(Path(prefix_client.__file__)),"prefix_suite.py":sha(Path(__file__))})


def main():
    legacy.dense.native.client_call=client_call
    legacy.dense.native.run_suite=run
    legacy.dense.run.prior.parser=prefix_client.parser
    legacy.dense.native.main()


if __name__=="__main__":
    main()
