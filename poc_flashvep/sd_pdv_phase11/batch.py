"""Register the Phase XI serving and observer entry points."""

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase10 import batch as prior


if __name__ == "__main__":
    registry.SERVERS.update({__package__ + ".serve", __package__ + ".physical"})
    prior.main()
