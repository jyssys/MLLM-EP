"""Use the existing exclusive GPU lease and approved burner guard."""

from ..sd_pdv_phase10 import launch


if __name__ == "__main__":
    launch.__package__ = __package__
    launch.main()
