"""Take a disjoint consecutive slice of a frozen native-order trace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--begin", type=int, required=True)
    cli.add_argument("--count", type=int, required=True)
    args = cli.parse_args()
    if args.begin < 0 or args.count <= 0:
        cli.error("Select a valid frozen trace interval")
    content = args.source.read_bytes()
    document = json.loads(content)
    selected = document["requests"][args.begin:args.begin + args.count]
    if len(selected) != args.count:
        cli.error("The source does not contain the complete held-out interval")
    initial = selected[0]["arrival_unit_s"]
    for row in selected:
        row["arrival_unit_s"] -= initial
    document.update(requests=selected, previous_trace_sha256=sha256(content).hexdigest(),
                    previous_trace=str(args.source.resolve()), slice_begin=args.begin, count=args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(document, out, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
