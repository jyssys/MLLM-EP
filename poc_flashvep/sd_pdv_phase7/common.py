"""Shared receipt primitives. Training and evaluation use different roots."""

from hashlib import file_digest, sha256
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False,
                  indent=None if compact else 2, separators=(",", ":") if compact else None)
        stream.write("\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def origin(row):
    source = row.get("source") or row.get("unique_source_id") or row["id"]
    return source.split("/pressure-", 1)[0].split("/phase7-repeat-", 1)[0]


def stable_rank(salt, value):
    return fingerprint([salt, value])
