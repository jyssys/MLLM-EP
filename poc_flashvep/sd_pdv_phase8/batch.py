"""Allow the extended observer in the approved GPU reservation runner."""

import json
from pathlib import Path
import sys

from ..sd_pdv_phase4 import batch as registry
from ..sd_pdv_phase6 import batch


def main():
    registry.SERVERS.add(__package__+".serve")
    if "--plan" in sys.argv:
        items=json.loads(Path(sys.argv[sys.argv.index("--plan")+1]).read_text())["runs"]
        reference=__package__+".natural_reference"
        if {row["module"] for row in items}=={reference}:
            registry.REPLAY=reference
    batch.main()


if __name__=="__main__":
    main()
