"""Run a targeted contrast of the two existing PD/V ratios."""

import sys

from . import launch


def main():
    # The full architecture tables still use the unchanged three-GPU suite.
    # This subset is not eligible for an architecture-selection decision.
    modes = [value for flag,value in zip(sys.argv,sys.argv[1:]) if flag=="--mode"]
    help_requested = "--help" in sys.argv or "-h" in sys.argv
    if not help_requested and (modes not in (["screen"],["ratio_confirm"]) or
                               sys.argv.count("--cell")!=1 or "--decision" in sys.argv):
        raise SystemExit("Use screen or ratio_confirm with one matched workload.")
    # Keep the confirmation purpose in the registration. The downstream
    # collector archives the trace but does not score an architecture policy.
    launch.MODES = {"screen":"dev","ratio_confirm":"confirm"}
    launch.LAYOUTS = {3: {key: launch.LAYOUTS[3][key] for key in ("h2v1", "h1v2")}}
    launch.main()


if __name__ == "__main__":
    main()
