"""Run the capacity-study client through the existing native vLLM launcher."""

from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import sha, write
from ..pdv_dense_motivation import suite as dense
from . import online


def client_call(case, ready, job, args):
    command = dense.dense_client(case,ready,job,args)
    if job.get("runner","run") == "run":
        command[3] = __package__ + ".online"
    return command


def run(args):
    dense.run_recorded(args)
    write(args.root/"capacity_client_sources.json", {"online.py":sha(Path(online.__file__)),
                                                    "suite.py":sha(Path(__file__))})


def main():
    dense.native.client_call = client_call
    dense.native.run_suite = run
    dense.run.prior.parser = online.parser
    dense.native.main()


if __name__ == "__main__":
    main()
