"""Read cumulative physical GPU link payload counters without changing them."""

import re
import subprocess
import time


def snapshot(devices):
    stamp = time.monotonic()
    values = {}
    try:
        output = subprocess.check_output(["nvidia-smi", "nvlink", "-gt", "d", "-i", ",".join(devices)], text=True,
                                         stderr=subprocess.STDOUT, timeout=5)
        current = None
        for line in output.splitlines():
            if uuid := re.search(r"UUID:\s*(GPU-[\w-]+)", line):
                current = values.setdefault(uuid[1], {})
            elif current is not None and (counter := re.search(r"Link (\d+): Data (Tx|Rx): (\d+) KiB", line)):
                current.setdefault(counter[1], {})[counter[2].lower() + "_kib"] = int(counter[3])
        if set(values) != set(devices) or not all(values.values()) or any(
                set(row) != {"tx_kib", "rx_kib"} for links in values.values() for row in links.values()):
            return {"time": stamp, "error": "GPU payload counter schema unavailable"}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"time": stamp, "error": f"{type(exc).__name__}: {exc}"}
    return {"time": stamp, "per_link": values}


def delta(before, after):
    if "per_link" not in before or "per_link" not in after:
        return None
    first, last = before["per_link"], after["per_link"]
    diff = {}
    for device, links in last.items():
        if set(links) != set(first[device]):
            return None
        values = {key: sum(links[item][key] - first[device][item][key] for item in links)
                  for key in ("tx_kib", "rx_kib")}
        if min(values.values()) < 0:
            return None
        diff[device] = values
    return diff
