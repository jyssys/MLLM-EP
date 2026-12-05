"""Freeze the 128-question held-out cohort before the confirmatory starts."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","calibration","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.source.read_text())
    src=data["rows"]
    if len(src)!=256:
        p.error("This split was frozen for the 256-row pinned follow-up manifest.")
    excluded=(src[64:128]+src[240:256]+json.loads(a.calibration.read_text())["rows"])
    held=src[:64]+src[128:192]
    key=lambda r:r["question_sha256"]
    if len({key(x) for x in held})!=128 or set(map(key,held))&set(map(key,excluded)):
        raise ValueError("Held, warm, and screening questions must not overlap.")
    data.update(
        task="math500_dense_primary",split="held",rows=held,
        followup_manifest_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
        selected_half_open_ranges=[[0,64],[128,192]],
        reserved_screen_half_open_range=[64,128],
        reserved_warm_half_open_range=[240,256],
        calibration_manifest_sha256=hashlib.sha256(a.calibration.read_bytes()).hexdigest())
    with a.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False)


if __name__=="__main__":
    main()
