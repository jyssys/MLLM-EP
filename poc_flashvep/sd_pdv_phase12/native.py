"""Reuse the matched Native P/DV observer with a deferred host sink."""

from unittest.mock import patch

from ..sd_pdv_phase6 import serve


def main():
    # The package worker module is selected by Phase VI's plan builder.
    with patch.object(serve, '__package__', 'poc_flashvep.sd_pdv_phase11'):
        serve.main()


if __name__ == '__main__':
    main()
