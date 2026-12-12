"""Keep the actor scheduler and add a tag for single-message unpacking."""

from ..sd_pdv_phase5 import shared_actor
from ..sd_pdv_phase6.actor import TimedActor


class ExtendedActor(TimedActor):
    def __init__(self, args):
        super().__init__(args)
        scope=self._propose.__globals__
        prior=scope.get("unpack_control")
        if prior is None:
            return

        def measured(*a,**kw):
            if not (self.dma_marks and self.timing is not None and self.capture
                    and len(self.message_meta)==1):
                return prior(*a,**kw)
            lane,tick,ids=self.message_meta[0]
            with self.capture.range("SD8_REMOTE_CONTROL_UNPACK",
                                    dict(lane=lane,tick=tick,req=ids)):
                return prior(*a,**kw)

        scope["unpack_control"]=measured


if __name__=="__main__":
    shared_actor.AccountedActor=ExtendedActor
    shared_actor.main()
