"""Use the same capacity-study client with the pinned native TP launcher."""

from ..pdv_dense_motivation import tp_suite as native
from . import online, suite


def main():
    native.parser = online.parser
    native.dense_client = suite.client_call
    native.main()


if __name__ == "__main__":
    main()
