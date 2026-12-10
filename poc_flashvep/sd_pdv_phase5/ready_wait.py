"""Wake the pinned EngineCore's existing idle wait on a Draft reply."""

import inspect
import select
from textwrap import dedent
from time import monotonic,sleep


WAIT_SECONDS=.001


def wait_reply_or_native(scheduler):
    if not hasattr(scheduler,"outstanding") or not scheduler.outstanding.groups:
        sleep(WAIT_SECONDS)
        return
    lo=monotonic()
    ready,_,_=select.select([scheduler.ready_sock],[],[],WAIT_SECONDS)
    scheduler.idle_wait_s+=monotonic()-lo
    scheduler.idle_wakeups+=bool(ready)


def install():
    from vllm.v1.engine.core import EngineCoreProc

    original=EngineCoreProc._process_engine_step
    if getattr(original,"_sd5_ready_wait",False):
        return
    source=dedent(inspect.getsource(original))
    old="        time.sleep(0.001)"
    if source.count(old)!=1:
        raise RuntimeError("Pinned EngineCore idle wait changed.")
    code=source.replace(old,"        wait_reply_or_native(self.scheduler)")
    scope=original.__globals__|{"wait_reply_or_native":wait_reply_or_native}
    exec(compile(code,"<phase5-engine-ready-wait>","exec"),scope)
    replacement=scope[original.__name__]
    replacement._sd5_ready_wait=True
    EngineCoreProc._process_engine_step=replacement
