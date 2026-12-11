"""Keep the pinned fixed-shape replay when the HTTP lease exceeds 260 s."""

from types import SimpleNamespace
from unittest.mock import patch

import aiohttp

from ..sd_pdv_phase2 import interference


def session(*args, **kwargs):
    # Five 52 s observation windows plus settling exceed the previous
    # client deadline. This only extends the client deadline.
    kwargs["timeout"]=aiohttp.ClientTimeout(total=600)
    return aiohttp.ClientSession(*args, **kwargs)


def main():
    with patch.object(interference,"aiohttp",SimpleNamespace(
            ClientSession=session,ClientTimeout=aiohttp.ClientTimeout)):
        interference.main()


if __name__=="__main__":
    main()
