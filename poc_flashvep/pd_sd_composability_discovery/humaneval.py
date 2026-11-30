"""Run official HumanEval tests in a disposable filesystem and network namespace."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile


JUDGE = """
import ctypes
import errno
import json
import os
import resource
import sys

class CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

class CapData(ctypes.Structure):
    _fields_ = [(key, ctypes.c_uint32) for key in ("effective", "permitted", "inheritable")]

linux = ctypes.CDLL(None, use_errno=True)
if linux.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
    sys.exit(125)
for capability in range(64):
    if linux.prctl(24, capability, 0, 0, 0) and ctypes.get_errno() != errno.EINVAL:  # PR_CAPBSET_DROP
        sys.exit(125)
if linux.capset(ctypes.byref(CapHeader(0x20080522, 0)), (CapData * 2)()):  # LINUX_CAPABILITY_VERSION_3
    sys.exit(125)

seccomp = ctypes.CDLL("libseccomp.so.2")
seccomp.seccomp_init.restype = ctypes.c_void_p
seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
seccomp.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
policy = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
blocked = b"clone clone3 fork vfork socket socketpair unshare setns mount umount2 pivot_root chroot"
blocked += b" execve execveat ptrace bpf keyctl perf_event_open userfaultfd io_uring_setup pidfd_getfd"
for name in blocked.split():
    number = seccomp.seccomp_syscall_resolve_name(name)
    if number >= 0 and seccomp.seccomp_rule_add(policy, 0x00050000 | errno.EPERM, number, 0):
        sys.exit(125)
if seccomp.seccomp_load(policy):
    sys.exit(125)
seccomp.seccomp_release(policy)

program = json.load(sys.stdin)["program"]
status = os.dup(1)
with open("/captured-output", "wb") as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
try:
    exec(compile(program, "<humaneval>", "exec"), {})
except BaseException:
    os._exit(1)
os.write(status, b"PASS")
"""
ENV = {"PATH": "/usr/bin:/bin:/usr/sbin", "LC_ALL": "C.UTF-8", "PYTHONHASHSEED": "0"}
PYTHON = Path("/usr/bin/python3").resolve(strict=True)


def copy_at_root(source, root):
    target = root / source.relative_to("/")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def prepare(root):
    version = subprocess.check_output([str(PYTHON), "-I", "-S", "-c",
                                       "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                                      text=True, env=ENV).strip()
    stdlib = Path("/usr/lib") / f"python{version}"
    shutil.copytree(stdlib, root / stdlib.relative_to("/"), symlinks=True)
    copy_at_root(PYTHON, root)
    cache = subprocess.check_output(["/sbin/ldconfig", "-p"], text=True, env=ENV)
    seccomp = next(Path(line.split("=>", 1)[1].strip()) for line in cache.splitlines()
                   if line.strip().startswith("libseccomp.so.2 "))
    copy_at_root(seccomp, root)
    binary_paths = [str(PYTHON), str(seccomp), *(str(p) for p in stdlib.glob("lib-dynload/*.so"))]
    linked = subprocess.check_output(["/usr/bin/ldd", *binary_paths], text=True, env=ENV)
    for line in linked.splitlines():
        fields = line.replace("=>", " ").split()
        paths = [word for word in fields if word.startswith("/") and not word.endswith(":")]
        for filename in paths:
            copy_at_root(Path(filename), root)
    (root / "judge.py").write_text(JUDGE)


def execute(template, program):
    with tempfile.TemporaryDirectory(prefix="pdsd-humaneval-") as staging:
        root = Path(staging) / "sandbox"
        subprocess.run(["cp", "-a", "--reflink=auto", str(template), str(root)], check=True, env=ENV)
        command = [
            "/usr/bin/unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child=SIGKILL",
            "--net", "--ipc", "--uts", "--propagation", "unchanged", "/usr/sbin/chroot", str(root),
            str(PYTHON), "-I", "-S", "/judge.py",
        ]
        try:
            complete = subprocess.run(command, input=json.dumps({"program": program}), text=True, env=ENV,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=6)
        except subprocess.TimeoutExpired:
            return False
        return complete.returncode == 0 and complete.stdout == "PASS"


def completion(text, row):
    response = text.strip("\n")
    if response.lstrip().startswith("```"):
        fence = response.lstrip().split("```", 2)
        response = fence[1].partition("\n")[2].rstrip()
    if response.startswith(row["prompt"]):
        response = response[len(row["prompt"]):]
    program = response if response.lstrip().startswith(f"def {row['entry_point']}(") else row["prompt"] + response
    return program + "\n" + row["test"] + "\ncheck(" + row["entry_point"] + ")\n"
