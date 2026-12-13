"""Run the existing physical observer with deferred host event serialization."""

from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase6 import serve as previous
from ..sd_pdv_phase7.common import digest, write
from ..sd_pdv_phase10.serve import option


def main():
    args=sys.argv[1:]
    mode=option(args,"--observer")
    if (mode not in {"cupti","host"} or
            (mode=="host" and option(args,"--layouts")!="2p_1dv")):
        raise ValueError("The host-only contract measures the Native P/DV KV component.")
    out=Path(option(args,"--out"))
    folder=Path(__file__).parent
    write(out.with_suffix(".phase11_physical.json"),dict(args=args,observer=mode,
        host_sink="serialize_after_drain",
        source_sha256={k:digest(folder/k) for k in ("physical.py","worker.py","actor.py","events.py")}))
    with patch.object(previous,"__package__",__package__):
        previous.main()


if __name__=="__main__":
    main()
