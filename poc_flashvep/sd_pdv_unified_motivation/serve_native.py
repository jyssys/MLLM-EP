"""Keep the Phase XIII producer and add only external observation ranges."""

from unittest.mock import patch

from ..sd_pdv_phase6 import serve as protocol
from ..sd_pdv_phase13 import serve as runtime


def main():
    original=protocol.put_flag

    def assign(cmd,key,value):
        if key=="--worker-cls" and value=="poc_flashvep.sd_pdv_phase13.worker.NativeEvents":
            value=__package__+".nsight_marks.NativeNsightEvents"
        return original(cmd,key,value)

    with patch.object(protocol,"put_flag",assign):
        runtime.main()


if __name__=="__main__":
    main()
