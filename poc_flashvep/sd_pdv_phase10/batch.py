"""Register Phase X in the existing GPU lease runner."""

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase9 import batch as pinned


def main():
    registry.SERVERS.update({__package__ + ".serve", __package__ + ".external"})
    pinned.main()


if __name__ == "__main__":
    main()
