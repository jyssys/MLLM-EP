"""Allow the extended observer in the approved GPU reservation runner."""

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase6 import batch


def main():
    registry.SERVERS.add(__package__+".serve")
    batch.main()


if __name__=="__main__":
    main()
