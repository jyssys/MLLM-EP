"""Run candidate Python only inside a disposable, networkless root and PID namespace."""
import os
from pathlib import Path
import re
import signal
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile


SETUP = r'''
set -eu
root="$1"
src="$2"
mount --make-rprivate /
mount -t tmpfs -o nosuid,nodev,size=16M tmpfs "$root"
mkdir -p "$root/usr/bin" "$root/usr/lib" "$root/usr/lib64" "$root/tmp" "$root/proc"
mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"
mount --bind /usr/lib "$root/usr/lib"
mount -o remount,bind,ro,nosuid,nodev "$root/usr/lib"
if test -d /usr/lib64; then
    mount --bind /usr/lib64 "$root/usr/lib64"
    mount -o remount,bind,ro,nosuid,nodev "$root/usr/lib64"
fi
ln -s usr/lib "$root/lib"
ln -s usr/lib64 "$root/lib64"
touch "$root/usr/bin/python3" "$root/usr/bin/setpriv" "$root/candidate.py"
mount --bind "$(readlink -f /usr/bin/python3)" "$root/usr/bin/python3"
mount --bind /usr/bin/setpriv "$root/usr/bin/setpriv"
mount --bind "$src" "$root/candidate.py"
mount -o remount,bind,ro,nosuid,nodev "$root/candidate.py"
export PATH=/empty
exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all /usr/bin/python3 -I -B /candidate.py
'''


def run_case(code, stdin):
    with TemporaryDirectory(prefix="pdv-judge-") as d, TemporaryFile() as stdout, TemporaryFile() as stderr:
        root = Path(d, "root")
        root.mkdir()
        source = Path(d, "candidate.py")
        source.write_text(code)
        cmd = ["/usr/bin/prlimit", "--as=402653184", "--cpu=5", "--fsize=262144", "--nofile=32", "--core=0",
               "--", "/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--net", "--pid",
               "--ipc", "--fork", "--kill-child", "/usr/bin/bash", "-c", SETUP, "pdv-sandbox",
               str(root), str(source)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, start_new_session=True,
                                env={"PATH":"/usr/sbin:/usr/bin","LANG":"C.UTF-8"})
        try:
            proc.communicate(stdin.encode(), timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return False, "", "timeout"
        stdout.seek(0)
        stderr.seek(0)
        return proc.returncode==0, stdout.read().decode(errors="replace"), stderr.read(1500).decode(errors="replace")


def check_python(text, tests):
    code = re.findall(r"```(?:python3?|py)\s*\n(.*?)```", text, flags=re.I | re.S)
    if not code or not tests:
        return False
    for t in tests:
        if t["testtype"] != "stdin":
            raise ValueError("Only trusted stdin/stdout test metadata is supported.")
        ok, output, err = run_case(code[-1], t["input"])
        if any(x in err for x in ("unshare:", "mount:", "chroot:", "setpriv:")):
            raise RuntimeError(f"Code isolation setup failed: {err}")
        if not ok or output.split() != t["output"].split():
            return False
    return True
