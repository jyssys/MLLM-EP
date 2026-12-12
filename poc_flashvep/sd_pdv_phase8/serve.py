"""Use the Phase VI serving path with additional remote-only event tags."""

from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase6 import serve as legacy
from ..sd_pdv_phase7.common import write


def main():
    out=(Path(sys.argv[sys.argv.index("--out")+1]) if "--out" in sys.argv else None)
    here=Path(__file__).parent
    sources={k:(here/k).read_bytes() for k in ("serve.py","worker.py","actor.py")}
    try:
        # The pinned observer resolves worker and actor imports from its
        # package. Only those imports change. The scheduler does not change.
        with (patch.object(legacy,"__package__",__package__),
              patch.object(legacy,"PEER_PHYSICAL_OBSERVER",True)):
            legacy.main()
    finally:
        if out is not None and out.is_dir():
            archive=out/"phase8_source"
            archive.mkdir()
            for name,payload in sources.items():
                with (archive/name).open("xb") as fp:
                    fp.write(payload)
            write(out/"phase8_observer.json",dict(argv=sys.argv,
                scope="REMOTE_ONLY_PACKING_TAGS",
                feature_view_marks=os.environ.get("SD8_FEATURE_VIEW_MARKS")=="1",
                source_sha256={name:sha256(payload).hexdigest() for name,payload in sources.items()}))


if __name__=="__main__":
    main()
