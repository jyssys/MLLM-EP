"""Build a suite for pre-client startup failures only."""
import argparse
import json
from pathlib import Path

from .probe import write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("suite","progress","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    states={r["name"]:r for r in json.loads(a.progress.read_text())["cases"]}
    suite=json.loads(a.suite.read_text())
    if set(states)!={c["name"] for c in suite}:
        raise ValueError("Require a closed receipt for every original startup.")
    retry=[case for case in suite if states[case["name"]]["status"]=="FAILED_STARTUP"]
    if not retry or any(states[c["name"]]["clients"] for c in retry):
        raise ValueError("Retry only pre-client startup failures.")
    write(a.out,retry)


if __name__=="__main__":
    main()
