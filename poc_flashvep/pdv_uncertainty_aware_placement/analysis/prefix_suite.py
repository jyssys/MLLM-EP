"""Forward a separately registered risk ablation to the original Native suite."""

from ...pdv_capacity_aware_placement import suite as legacy
from .. import prefix_client, prefix_suite
from . import hidden_client


def client_call(case, ready, job, args):
    command=prefix_suite.client_call(case,ready,job,args)
    if command[3]!=prefix_client.__name__:
        raise ValueError("The risk ablation needs the original Native Prefix Client.")
    command[3]=hidden_client.__name__
    return command


def main():
    legacy.dense.native.client_call=client_call
    legacy.dense.native.run_suite=prefix_suite.run
    legacy.dense.run.prior.parser=prefix_client.parser
    legacy.dense.native.main()


if __name__=="__main__":
    main()
