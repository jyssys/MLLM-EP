"""Reverse case and treatment order for a second physical GPU block."""
import argparse
import json
from pathlib import Path

from .probe import write


def reverse(cases):
    """Use the same settings and seeds, but reverse every execution order."""
    return [dict(case, arms=list(reversed(case["arms"]))) for case in reversed(cases)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write(a.output, reverse(json.loads(a.source.read_text())))


if __name__ == "__main__":
    main()
