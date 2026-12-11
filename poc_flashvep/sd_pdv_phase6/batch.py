"""Use the pinned reservation harness for Phase VI arms."""

import json
from pathlib import Path
import sys

from ..sd_pdv_phase4 import batch
from ..sd_pdv_phase5 import serve


def main():
    batch.SERVERS.update({__package__+".serve",serve.__name__})
    if "--plan" in sys.argv:
        work=json.loads(Path(sys.argv[sys.argv.index("--plan")+1]).read_text())["runs"]
        if {row["module"] for row in work}=={__package__+".replay_control"}:
            batch.REPLAY=__package__+".replay_control"
    batch.main()


if __name__ == "__main__":
    main()
