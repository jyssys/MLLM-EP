"""Reuse the pinned Native launcher for both quality probes and live TTS."""

import sys

from ..pdv_capacity_aware_placement import suite as legacy


def client(case,ready,job,args):
    modules={"contractbench":"processbench","genprm":"genprm_card","rprm":"rprm_probe"}
    if job.get("runner") in modules:
        module=modules[job["runner"]]
        return [sys.executable,"-B","-m",__package__+"."+module,
                "--ready",str(ready),"--prm",str(args.prm),
                "--manifest",str(args.manifests/(job["manifest"]+".json")),
                "--out",str(case/(job["name"]+".json.gz")),*job["args"]]
    if job.get("runner")=="contractreplay":
        return [sys.executable,"-B","-m",__package__+".legacy_replay",
                "--ready",str(ready),"--prm",str(args.prm),
                "--out",str(case/(job["name"]+".json")),*job["args"]]
    command=legacy.client_call(case,ready,job,args)
    if job.get("runner","run")=="run":
        command[3]=__package__+".run"
    return command


def main():
    from .run import parser
    legacy.dense.native.client_call=client
    legacy.dense.native.run_suite=legacy.run
    legacy.dense.run.prior.parser=parser
    legacy.dense.native.main()


if __name__=="__main__":
    main()
