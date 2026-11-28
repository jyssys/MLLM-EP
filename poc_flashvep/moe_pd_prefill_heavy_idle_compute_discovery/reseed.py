"""Freeze a new Poisson arrival series without changing the original prompts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--repeat",type=int,default=1,help="Repeat the prompt roster with unique identities")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.repeat<1:
        parser.error("Repeat count must be positive")
    original = args.source.read_bytes()
    trace = json.loads(original)
    trace["seed"] = args.seed
    trace["prior_trace_sha256"] = sha256(original).hexdigest()
    if args.repeat>1:
        trace["roster_repetitions"] = args.repeat
        trace["requests"] = [row | {"request_id":f"{row['request_id']}/repeat-{i}"}
                             for i in range(args.repeat) for row in trace["requests"]]
    rng = random.Random(args.seed)
    arrival = 0.0
    for row in trace["requests"]:
        row["arrival_unit_s"] = arrival
        arrival += rng.expovariate(1.0)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    encoded = (json.dumps(trace,separators=(",",":"))+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(encoded)
    print(args.out,len(trace["requests"]),sha256(encoded).hexdigest())


if __name__=="__main__":
    main()
