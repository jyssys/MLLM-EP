"""Keep the earlier native worker launcher and use this campaign's measured client."""

from ..pdv_feedback_aware_placement import suite as native
from . import run


client_call = native.client_call
run_suite = native.run_suite


def dense_client(case, ready, job, a):
    if job.get("runner") == "processbench":
        import sys

        return [sys.executable, "-B", "-m", __package__ + ".processbench",
                "--ready", str(ready), "--prm", str(a.prm), "--manifest", job["manifest_path"],
                "--out", str(case / (job["name"] + ".json.gz")), *job["args"]]
    cli = client_call(case, ready, job, a)
    runner=job.get("runner","run")
    if runner in ("run","code","release"):
        cli[3] = __package__ + {"run":".run","code":".code_driver","release":".release_delay"}[runner]
        if "manifest_path" in job:
            cli[cli.index("--manifest") + 1] = job["manifest_path"]
    return cli


def run_recorded(a):
    import json
    from pathlib import Path
    from ..pd_tts_salience_workload_reduction.serve import sha, write

    root = a.root
    # Queued jobs can carry a fixed loopback port allocation in their
    # frozen suite. Keep new launches out of the kernel's ephemeral range.
    cases=json.loads(a.suite.read_text())
    port=cases[0].get("suite_base_port") if cases else None
    if port is not None:
        if not isinstance(port,int) or port<1024 or port+len(cases)*a.stride+128>=32768:
            raise ValueError("Use a valid low loopback port block for this suite.")
        print(f"Suite loopback base port {port} (CLI default {a.port})",flush=True)
        a.port=port
    run_suite(a)
    paths = [Path(run.__file__), Path(run.prior.__file__), Path(native.__file__)]
    sources={str(path.name if i == 0 else path.parent.name + "/" + path.name):
             sha(path) for i, path in enumerate(paths)}
    sources["dense_suite.py"]=sha(Path(__file__))
    write(root / "client_sources.json", sources)


def main():
    native.client_call = dense_client
    native.run_suite = run_recorded
    run.prior.parser = run.parser
    native.main()


if __name__ == "__main__":
    main()
