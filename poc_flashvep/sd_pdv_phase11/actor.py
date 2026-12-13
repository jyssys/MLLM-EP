"""Select the deferred host sink for the retained Shared Drafter."""

from unittest.mock import patch

from ..sd_pdv_phase6 import actor
from .events import BufferedSink


if __name__=="__main__":
    with patch.object(actor,"Sink",BufferedSink):
        actor.main()
