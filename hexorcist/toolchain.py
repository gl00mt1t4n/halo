"""Pinned gcc/binutils calls and the sandbox that runs compiled tests."""

import atexit
import os
import select
import shutil
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path

# Make the local gcc and the judged image's gcc agree: no endbr64, canaries, fortify calls,
# C23 surprises, or gcc-14 hard errors on implicit declarations.
FLAGS = (
    "-std=gnu17",
    "-fPIE",
    "-fno-asynchronous-unwind-tables",
    "-fcf-protection=none",
    "-fno-stack-protector",
    "-fno-stack-clash-protection",
    "-U_FORTIFY_SOURCE",
    "-fpermissive",
    "-w",
)
SANITIZE = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all")
GNU_STACK = '\t.section\t.note.GNU-stack,"",@progbits\n'
TOOL_TIMEOUT = 30.0
GIB = 1 << 30


@dataclass(frozen=True, slots=True)
class Tool:
    ok: bool
    output: str


@dataclass(frozen=True, slots=True)
class Exec:
    status: int | None  # exit code; None when killed by a signal
    signal: int | None
    timed_out: bool
    report: str


# Python's preexec_fn would fork the whole interpreter under the GIL: ~4 ms a spawn that serializes every
# worker thread, against ~0.3 ms for an exec'd util-linux `prlimit`.
def _limits(cpu: float, fsize: int, address_space: int | None = None) -> list[str]:
    limits = [f"--cpu={int(cpu) + 1}", f"--fsize={fsize}", "--core=0"]
    limits += [] if address_space is None else [f"--as={address_space}"]
    return ["prlimit", *limits, "--"]


def tool(argv: list[str], cwd: Path, timeout: float = TOOL_TIMEOUT, *, stdin_text: str | None = None) -> Tool:
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C", "TMPDIR": str(cwd)}
    # Own session: on timeout the whole group dies, so cc1 or as cannot keep the pipes open.
    with subprocess.Popen(
        # CPU limits apply per process, so they bound cc1 and as, not just the driver.
        [*_limits(timeout, 256 << 20, 4 * GIB), *argv],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL if stdin_text is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as proc:
        try:
            out, err = proc.communicate(input=stdin_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return Tool(ok=False, output=f"{argv[0]} timed out after {timeout:g} s")
    return Tool(ok=proc.returncode == 0, output=err + out)


def _first_line(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.splitlines()[0].strip()


@cache
def identity() -> str:
    return " | ".join(
        (
            "gcc " + _first_line(["gcc", "-dumpfullversion"]),
            _first_line(["gcc", "-dumpmachine"]),
            _first_line(["as", "--version"]),
        )
    )


def compile_c(cwd: Path, name: str, opt: str, extra: tuple[str, ...] = ()) -> Tool:
    """Compile `name.c` into `name.o`, keeping `name.i` and `name.s` beside it."""
    return tool(["gcc", "-c", f"-{opt}", *FLAGS, *extra, "-save-temps=obj", f"{name}.c", "-o", f"{name}.o"], cwd)


def compile_c_stdin(cwd: Path, code: str, out: str, opt: str, extra: tuple[str, ...] = ()) -> Tool:
    """Compile C from stdin into `out.o` without writing source, preprocessed, or assembly files to disk."""
    return tool(["gcc", "-x", "c", "-", "-c", f"-{opt}", *FLAGS, *extra, "-o", f"{out}.o"], cwd, stdin_text=code)


def assemble(cwd: Path, name: str, listing: str) -> Tool:
    (cwd / f"{name}.s").write_text(listing.rstrip("\n") + "\n" + GNU_STACK)
    return tool(["as", f"{name}.s", "-o", f"{name}.o"], cwd)


def localize(cwd: Path, obj: str) -> Tool:
    # A candidate that defines strcmp or main can then neither interpose on the harness nor clash with it.
    return tool(["objcopy", "--keep-global-symbol=func0", obj], cwd)


def link(cwd: Path, objs: list[str], out: str, extra: tuple[str, ...] = ()) -> Tool:
    return tool(["gcc", "-pie", *extra, *objs, "-o", out, "-lm"], cwd)


# Installs a seccomp filter, then execs the test program, which keeps it for life; root gets no exemption.
# A refused call fails with EPERM, so the program sees an error, not a crash.
LAUNCHER = r"""
#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#define LOAD(at) BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (at))
#define RET(action) BPF_STMT(BPF_RET | BPF_K, (action))
#define IF(value, yes, no) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (value), (yes), (no))
#define ARG(i) (offsetof(struct seccomp_data, args) + 8 * (i))
#define DENY RET(SECCOMP_RET_ERRNO | EPERM)
#define ALLOW RET(SECCOMP_RET_ALLOW)
#define BLOCK(nr) IF(nr, 0, 1), DENY
/* Opening for write, create or truncate is refused; reads stay open for the dynamic loader. */
#define READ_ONLY(nr, at) IF(nr, 0, 4), LOAD(ARG(at)), BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, WRITES, 0, 1), DENY, ALLOW
/* Signals may target only this process (pid 0 is its own group, which holds only it): abort() still works. */
#define SELF_ONLY(nr) IF(nr, 0, 5), LOAD(ARG(0)), IF(self, 2, 0), IF(0, 1, 0), DENY, ALLOW
#define WRITES (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC)

int main(int argc, char **argv) {
    if (argc < 2) return 127;
    uint32_t self = (uint32_t)getpid();
    uint64_t path = (uint64_t)(uintptr_t)argv[1];
    struct sock_filter filter[] = {
        LOAD(offsetof(struct seccomp_data, arch)), IF(AUDIT_ARCH_X86_64, 1, 0), RET(SECCOMP_RET_KILL_PROCESS),
        LOAD(offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1), DENY, /* the x32 ABI's numbers */
        /* exec only the test program: the one call whose path pointer is ours */
        IF(__NR_execve, 0, 6), LOAD(ARG(0)), IF((uint32_t)path, 0, 3), LOAD(ARG(0) + 4), IF((uint32_t)(path >> 32), 0, 1),
        ALLOW, DENY,
        READ_ONLY(__NR_open, 1), READ_ONLY(__NR_openat, 2),
        SELF_ONLY(__NR_kill), SELF_ONLY(__NR_tkill), SELF_ONLY(__NR_tgkill),
        BLOCK(__NR_fork), BLOCK(__NR_vfork), BLOCK(__NR_clone), BLOCK(__NR_clone3), BLOCK(__NR_execveat),
        BLOCK(__NR_socket), BLOCK(__NR_socketpair), BLOCK(__NR_creat), BLOCK(__NR_openat2),
        BLOCK(__NR_open_by_handle_at), BLOCK(__NR_unlink), BLOCK(__NR_unlinkat), BLOCK(__NR_rename),
        BLOCK(__NR_renameat), BLOCK(__NR_renameat2), BLOCK(__NR_rmdir), BLOCK(__NR_mkdir), BLOCK(__NR_mkdirat),
        BLOCK(__NR_link), BLOCK(__NR_linkat), BLOCK(__NR_symlink), BLOCK(__NR_symlinkat), BLOCK(__NR_mknod),
        BLOCK(__NR_mknodat), BLOCK(__NR_truncate), BLOCK(__NR_chmod), BLOCK(__NR_fchmod), BLOCK(__NR_fchmodat),
#ifdef __NR_fchmodat2
        BLOCK(__NR_fchmodat2),
#endif
        BLOCK(__NR_chown), BLOCK(__NR_fchown), BLOCK(__NR_lchown), BLOCK(__NR_fchownat),
        BLOCK(__NR_utime), BLOCK(__NR_utimes), BLOCK(__NR_utimensat),
        BLOCK(__NR_futimesat), BLOCK(__NR_setxattr), BLOCK(__NR_lsetxattr), BLOCK(__NR_fsetxattr),
        BLOCK(__NR_removexattr), BLOCK(__NR_lremovexattr), BLOCK(__NR_fremovexattr), BLOCK(__NR_ptrace),
        BLOCK(__NR_process_vm_readv), BLOCK(__NR_process_vm_writev), BLOCK(__NR_pidfd_open),
        BLOCK(__NR_pidfd_send_signal), BLOCK(__NR_rt_sigqueueinfo), BLOCK(__NR_rt_tgsigqueueinfo),
        BLOCK(__NR_prlimit64), BLOCK(__NR_setpriority), BLOCK(__NR_sched_setaffinity),
        /* io_uring would run file and socket operations past the filter */
        BLOCK(__NR_io_uring_setup), BLOCK(__NR_io_uring_enter), BLOCK(__NR_io_uring_register),
        ALLOW,
    };
    struct sock_fprog program = {sizeof filter / sizeof filter[0], filter};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program)) return 126;
    execv(argv[1], argv + 1);
    return 127;
}
"""
_launcher_lock = threading.Lock()


@cache
def _build_launcher() -> Path:
    home = Path(tempfile.mkdtemp(prefix="hx-launcher-"))
    atexit.register(shutil.rmtree, home, ignore_errors=True)
    (home / "launcher.c").write_text(LAUNCHER)
    built = tool(["gcc", "-O2", "-std=gnu17", "launcher.c", "-o", "launcher"], home)
    exe = home / "launcher"
    # Fail loud: a host that refuses seccomp must not grade answers unsandboxed.
    if not built.ok or subprocess.run([str(exe), shutil.which("true") or "/bin/true"], check=False).returncode:
        raise RuntimeError(f"the seccomp launcher does not build or run on this host:\n{built.output}")
    return exe


def launcher() -> Path:
    with _launcher_lock:
        return _build_launcher()


def run(exe: Path, timeout: float, *, asan: bool = False) -> Exec:
    """Run `exe` from a fresh empty directory with no input, no stderr, and stdout captured to a report.

    Every run goes through the seccomp launcher except ASan runs: those are the factory's own builds.
    """
    sandbox = _limits(timeout, 1 << 20, None if asan else GIB)
    sandbox += [] if asan else [str(launcher())]
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C"}
    if asan:
        env["ASAN_OPTIONS"] = "detect_leaks=0"
    with tempfile.TemporaryDirectory(prefix="hx-run-") as tmp:
        cwd = Path(tmp, "cwd")
        cwd.mkdir()
        report = Path(tmp, "report")
        with report.open("wb") as out:
            proc = subprocess.Popen(
                [*sandbox, str(exe)],
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            # Popen.wait(timeout) sleep-polls (up to 50 ms a nap on 3.12); a pidfd wakes the moment the child exits.
            pidfd = os.pidfd_open(proc.pid)
            try:
                waiter = select.poll()
                waiter.register(pidfd, select.POLLIN)
                timed_out = not waiter.poll(timeout * 1000)
            finally:
                os.close(pidfd)
            if timed_out:
                os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
        text = report.read_bytes().decode(errors="replace")
    if code < 0:
        return Exec(status=None, signal=-code, timed_out=timed_out, report=text)
    return Exec(status=code, signal=None, timed_out=timed_out, report=text)
