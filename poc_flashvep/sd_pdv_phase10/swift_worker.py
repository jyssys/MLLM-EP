"""Set a local checkpoint prefix before entering the official benchmark."""

from runpy import run_path
import sys


def main():
    from tinychat.utils import exp_configs

    exp_configs.ckpt_prefix=sys.argv[1]
    sys.argv=sys.argv[2:]
    run_path(sys.argv[0],run_name="__main__")


if __name__=="__main__":
    main()
