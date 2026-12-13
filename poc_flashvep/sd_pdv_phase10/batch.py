"""Register Phase X in the existing GPU lease runner."""

import json
from pathlib import Path
import sys

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase9 import batch as pinned


def main():
    registry.SERVERS.update({__package__ + ".serve", __package__ + ".external",
                             __package__ + ".spectre", __package__ + ".swift",
                             __package__ + ".tp_activity"})
    if "--plan" in sys.argv:
        items=json.loads(Path(sys.argv[sys.argv.index("--plan")+1]).read_text())
        if len(items["gpus"].split(","))==1 and {r["module"] for r in items["runs"]}=={__package__+".swift"}:
            registry.REPLAY=__package__+".swift"
    pinned.main()


if __name__ == "__main__":
    main()
