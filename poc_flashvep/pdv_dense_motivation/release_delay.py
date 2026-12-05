"""Hold score delivery after an actual native V RPC, for a causal diagnostic only."""

import asyncio
import sys
from time import monotonic

from ..pdv_feedback_aware_placement import replay
from . import run


def eligible(tag, blocking, fixed):
    return "-warm-" not in tag and (blocking or bool(fixed and fixed.get("blocking")))


def main():
    frozen="--source" in sys.argv[1:]
    original_parser=replay.parser if frozen else run.parser
    cls=replay.Search if frozen else run.DenseSearch
    implementation=cls.verification

    def parser():
        p=original_parser()
        p.add_argument("--release-ms",type=int,required=True,
                       help="Controller delay after receiving a blocking V result. Does not hold a V worker slot.")
        return p

    async def delayed(self,row,nodes,out,name,round_id,ordinal,blocking,*,fixed=None):
        scores=await implementation(self,row,nodes,out,name,round_id,ordinal,blocking,fixed=fixed)
        if eligible(out["tag"],blocking,fixed):
            span=next(x for x in reversed(out["verifications"]) if x["id"]==name)
            began=monotonic()
            if self.a.release_ms:
                await asyncio.sleep(self.a.release_ms/1e3)
            span.update(release_control_ms=self.a.release_ms,release_start_s=began,release_completed_s=monotonic())
        return scores

    cmd=sys.argv[1:]
    if "--release-ms" in cmd:
        value=int(cmd[cmd.index("--release-ms")+1])
        if not 0<=value<=1000:
            raise ValueError("Use a delay from 0 to 1000 milliseconds per blocking score.")
    cls.verification=delayed
    if frozen:
        replay.parser=parser
        replay.main()
    else:
        run.parser=parser
        run.main()


if __name__=="__main__":
    main()
