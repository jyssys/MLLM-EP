"""Register the scheduler wrapper in the existing GPU lease runner."""

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase8 import batch as pinned


def main():
    registry.SERVERS.add(__package__ + ".serve")
    pinned.main()


if __name__ == "__main__":
    main()
