"""Run Phase V plans through the existing GPU reservation harness."""

from ..sd_pdv_phase4 import batch


def main():
    batch.SERVERS.update({__package__ + ".serve",__package__ + ".reference"})
    batch.main()


if __name__ == "__main__":
    main()
