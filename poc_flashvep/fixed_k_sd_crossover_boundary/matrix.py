"""Select a small independent stage-calibrated screen and run its frozen matrix."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from .evidence import read, scan, stage_calibration, write


ARCHITECTURES = {
    "phase64": ("dp", 8192, ["--replicas", "4", "--mixed-chunk-cap", "64"]),
    "phase128": ("dp", 8192, ["--replicas", "4", "--mixed-chunk-cap", "128"]),
    "fixed256": ("dp", 256, ["--replicas", "4"]),
    "fixed512": ("dp", 512, ["--replicas", "4"]),
    "2p2d": ("pd", 8192, ["--prefill-workers", "2", "--decode-workers", "2"]),
    "3p1d": ("pd", 8192, ["--prefill-workers", "3", "--decode-workers", "1"]),
    "1p3d": ("pd", 8192, ["--prefill-workers", "1", "--decode-workers", "3"]),
    "hybrid50": ("hybrid", 8192, ["--hybrid-pd-pct", "50", "--mixed-chunk-cap", "128"]),
    "dp2phase": ("dp", 8192, ["--replicas", "2", "--mixed-chunk-cap", "128"]),
    "dp2fixed": ("dp", 256, ["--replicas", "2"]),
    "1p1d": ("pd", 8192, ["--prefill-workers", "1", "--decode-workers", "1"]),
    "dp8phase": ("dp", 8192, ["--replicas", "8", "--mixed-chunk-cap", "128"]),
    "dp8fixed": ("dp", 256, ["--replicas", "8"]),
    "4p4d": ("pd", 8192, ["--prefill-workers", "4", "--decode-workers", "4"]),
    "5p3d": ("pd", 8192, ["--prefill-workers", "5", "--decode-workers", "3"]),
    "6p2d": ("pd", 8192, ["--prefill-workers", "6", "--decode-workers", "2"]),
}


def stage_bounds(root, method, series="stages"):
    online, _ = scan(root)
    result = stage_calibration(root, online, series)
    p = {r["name"]: r["request_throughput"] for r in result["prefill"] if r["decoder"] == method}
    d = {}
    for stratum in ("low", "mixed", "high"):
        measured = [r for r in result["decode"] if f"-{method}-" in r["epoch"] and
                    r["case"].startswith(f"{stratum}-") and r["evidence"] == "MEASURED_PHYSICAL" and
                    r["decode_pass"] >= .95 * r["n"] and r["completed"] == r["n"]]
        if measured:
            d[stratum] = max(measured, key=lambda r: r["tps"])
    if set(p) != {"low", "mixed", "high"} or set(d) != set(p):
        raise ValueError(f"Independent source and receiver capacity calibration incomplete for {method}")
    return p, d


def screening_cases(p, d, prefix):
    p2 = 2 * min(p.values())
    middle = median(r["tps"] for r in d.values())
    loads = {}
    cases = []
    for width in (128, 256, 512):
        # A burst service rate brackets a load worth screening. In steady
        # serving both actual batch formation and handoff timing can move it.
        pivot = min(p2, middle / width)
        ratios = (.85, 1.0, 1.12) if width == 128 else (.95,)
        loads[width] = [round(pivot * ratio, 3) for ratio in ratios]
        for index, rate in enumerate(loads[width]):
            for stratum in ("low", "high"):
                name = f"o{width}-{index}-{stratum}"
                path = prefix.parent / f"{prefix.name}{width}-{stratum}.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                cases.append({"name": name, "path": str(path), "qps": rate, "natural": False})
    return cases, loads


def build(args):
    p, d = stage_bounds(args.root, args.method, args.calibration_series)
    cases, loads = screening_cases(p, d, args.prefix.resolve())
    method = args.method
    # The service estimates come from calibration prompts. Screening uses
    # document-disjoint held-out inputs and a fixed absolute offering rate.
    description = {"method": method, "width": 15 if method == "dflash" else 3,
                   "physical_devices": "4,5,6,7", "n": args.count, "series": "screen",
                   "configurations": args.configurations, "calibration_series": args.calibration_series, "estimated_p_rps": p,
                   "estimated_d_slo_tps": {key: value["tps"] for key, value in d.items()},
                   "decode_calibration_batch": {key: value["n"] for key, value in d.items()},
                   "registered_absolute_rates": loads, "cases": cases, "options": []}
    write(args.plan, description)
    print(json.dumps({key: description[key] for key in ("registered_absolute_rates", "estimated_p_rps", "estimated_d_slo_tps")}))


def plan_natural(args):
    online, _ = scan(args.root)
    measured = [a for a in online if a["finished"] and a["series"].startswith(args.calibration_prefix)
                and a["name"] == args.calibration_case and a["evidence"] == "MEASURED_ONLINE"]

    def key(arm):
        latency = arm["e2e_ms"]["p95"] or float("inf")
        return (0, latency, -arm["goodput"]) if arm["decode_fraction"] >= .95 else (
            1, -arm["decode_fraction"], latency)

    references = []
    for mode in ("dp", "pd"):
        arms = [a for a in measured if a["mode"] == mode]
        if not arms:
            raise ValueError(f"No completed {mode} natural calibration for {args.calibration_case}")
        references.append(min(arms, key=key))
    overall = min(measured, key=key)
    if overall["mode"] == "hybrid":
        references.append(overall)
    selected = [r["series"].removeprefix(args.calibration_prefix) for r in references]
    trace = args.trace.resolve(strict=True)
    plan = {"method": "dflash", "width": 15, "physical_devices": "4,5,6,7", "series": args.series,
            "n": args.count, "configurations": selected, "wall_seconds": args.wall_seconds,
            "calibration": [r["epoch"] for r in references], "calibration_case": args.calibration_case,
            "preferred_configuration": overall["series"].removeprefix(args.calibration_prefix),
            "selection": "lowest E2E among absolute-feasible DP and PD on calibration sources; otherwise highest attainment",
            "options": ["--retirement-counters"] if args.retirement_counters else [],
            "cases": [{"name": args.case, "path": str(trace), "qps": args.qps, "natural": True}]}
    write(args.plan, plan)
    print(json.dumps({"series": args.series, "case": args.case, "configurations": selected}), flush=True)


def drive(args):
    plan = read(args.plan)
    root = args.root.resolve()
    source = Path(__file__).with_name("campaign.sh")
    script = root / f"{plan['series']}-{plan['method']}-campaign.sh"
    if not script.exists():
        script.write_bytes(source.read_bytes())
    serving = []
    for case in plan["cases"]:
        serving.extend(["--case", f"{case['name']}:{case['path']}:{case['qps']}"])
        if case.get("natural"):
            serving.extend(["--natural-case", case["name"]])
    driver = source.resolve().parents[2]
    env = os.environ | {"PDSD_RUN_ROOT": str(root), "PYTHONDONTWRITEBYTECODE": "1",
                        "FIXED_K_DRIVER_ROOT": str(driver)}
    if "wall_seconds" in plan:
        env["PDSD_WALL_SECONDS"] = str(plan["wall_seconds"])
    failures = []
    for config in plan["configurations"]:
        mode, cap, options = ARCHITECTURES[config]
        series = f"{plan['series']}-{config}"
        command = ["bash", str(script), "run", series, plan["physical_devices"], mode,
                   plan["method"], str(plan["width"]), str(cap), "--limit", str(plan["n"]),
                   *options, *plan.get("options", []), *serving]
        print(datetime.now().astimezone().isoformat(), json.dumps(command), flush=True)
        rc = subprocess.run(command, env=env, check=False).returncode
        if rc:
            failures.append({"configuration": config, "exit": rc})
    if failures:
        write(root / f"{plan['series']}-{plan['method']}-failures.json", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build_cli, natural_cli, drive_cli = sub.add_parser("plan"), sub.add_parser("plan-natural"), sub.add_parser("run")
    for cli in (build_cli, natural_cli, drive_cli):
        cli.add_argument("--root", required=True, type=Path)
        cli.add_argument("--plan", required=True, type=Path)
    build_cli.add_argument("--prefix", required=True, type=Path)
    build_cli.add_argument("--method", choices=("dflash", "eagle3"), default="dflash")
    build_cli.add_argument("--count", type=int, default=128)
    build_cli.add_argument("--calibration-series", default="stages")
    build_cli.add_argument("--configurations", nargs="+", choices=ARCHITECTURES,
                           default=["phase128", "3p1d", "fixed256", "2p2d", "fixed512", "1p3d", "hybrid50"])
    natural_cli.add_argument("--case", required=True)
    natural_cli.add_argument("--calibration-case", required=True)
    natural_cli.add_argument("--calibration-prefix", default="natural-screen-")
    natural_cli.add_argument("--trace", required=True, type=Path)
    natural_cli.add_argument("--series", required=True)
    natural_cli.add_argument("--qps", type=float, default=1.9)
    natural_cli.add_argument("--count", type=int, default=3500)
    natural_cli.add_argument("--wall-seconds", type=int, default=5100)
    natural_cli.add_argument("--retirement-counters", action="store_true")
    args = parser.parse_args()
    {"plan": build, "plan-natural": plan_natural, "run": drive}[args.action](args)


if __name__ == "__main__":
    main()
