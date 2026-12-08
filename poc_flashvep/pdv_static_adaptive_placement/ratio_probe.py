"""Run a targeted development contrast of the two existing PD/V ratios."""

import sys

from . import launch


def main():
    # The full architecture tables still use the unchanged three-GPU suite.
    # This subset is not eligible for an architecture-selection decision.
    if "--mode" not in sys.argv or sys.argv[sys.argv.index("--mode") + 1] != "screen":
        raise SystemExit("Use this two-ratio probe only for development screening.")
    launch.LAYOUTS = {3: {key: launch.LAYOUTS[3][key] for key in ("h2v1", "h1v2")}}
    launch.main()


if __name__ == "__main__":
    main()
