"""Run the existing Clean/Profile/Clean protocol with graph-node capture."""
import signal
import subprocess

from ..pd_salience_asymmetric_prefill import native


class NodeCapture:
    def __getattr__(self,name):
        return getattr(subprocess,name)

    def Popen(self,args,**kwargs):
        if args and args[0]=="nsys":
            args=["--cuda-graph-trace=node" if v=="--cuda-graph-trace=graph" else v
                  for v in args]
        return subprocess.Popen(args,**kwargs)


def stop(*_):
    raise KeyboardInterrupt


if __name__=="__main__":
    native.subprocess=NodeCapture()
    signal.signal(signal.SIGTERM,stop)
    native.main()
