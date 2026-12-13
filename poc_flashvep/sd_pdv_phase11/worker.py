"""Keep the same physical callbacks and record only a different host sink."""

from unittest.mock import patch

from ..sd_pdv_phase6 import worker as previous
from .events import BufferedSink


class Buffered:
    def initialize_from_config(self,*args,**kwargs):
        with patch.object(previous,"Sink",BufferedSink):
            return super().initialize_from_config(*args,**kwargs)


class NativePhysicalEvents(Buffered,previous.NativePhysicalEvents):
    pass


class NativeEvents(Buffered,previous.NativeEvents):
    pass


class SharedPhysicalEvents(Buffered,previous.SharedPhysicalEvents):
    pass


class PlacedPhysicalEvents(Buffered,previous.PlacedPhysicalEvents):
    pass
