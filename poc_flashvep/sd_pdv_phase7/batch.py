"""Allow the sealed Phase VII launcher in the existing reservation runner."""

from ..sd_pdv_phase4 import batch as base
from ..sd_pdv_phase6 import batch


def main():
    base.SERVERS.add(__package__+".deployment_launcher")
    batch.main()


if __name__=="__main__":
    main()
