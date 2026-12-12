"""Use the Phase VI serving path with additional remote-only event tags."""

from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase6 import serve as legacy
from ..sd_pdv_phase7.common import digest, write


def main():
    out=(Path(sys.argv[sys.argv.index("--out")+1]) if "--out" in sys.argv else None)
    try:
        # The pinned observer resolves worker and actor imports from its
        # package. Only those imports change. The scheduler does not change.
        with (patch.object(legacy,"__package__",__package__),
              patch.object(legacy,"PEER_PHYSICAL_OBSERVER",True)):
            legacy.main()
    finally:
        if out is not None and out.is_dir():
            here=Path(__file__).parent
            write(out/"phase8_observer.json",dict(argv=sys.argv,
                scope="REMOTE_ONLY_PACKING_TAGS",
                source_sha256={p.name:digest(p) for p in sorted(here.glob("*.py"))}))


if __name__=="__main__":
    main()
