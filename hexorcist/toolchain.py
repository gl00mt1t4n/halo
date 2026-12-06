"""Pinned gcc/binutils calls and the sandbox that runs compiled tests."""

import os
import select
import signal
import subprocess
import tempfile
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
def _limits(cpu: float, fsize: int, address_space: int | None = None, *, fork: bool = True) -> list[str]:
    limits = [f"--cpu={int(cpu) + 1}", f"--fsize={fsize}", "--core=0"]
    limits += [] if address_space is None else [f"--as={address_space}"]
    limits += [] if fork else ["--nproc=0"]
    return ["prlimit", *limits, "--"]


def tool(argv: list[str], cwd: Path, timeout: float = TOOL_TIMEOUT) -> Tool:
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C", "TMPDIR": str(cwd)}
    # Own session: on timeout the whole group dies, so cc1 or as cannot keep the pipes open.
    with subprocess.Popen(
        # CPU limits apply per process, so they bound cc1 and as, not just the driver.
        [*_limits(timeout, 256 << 20, 4 * GIB), *argv],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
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


def assemble(cwd: Path, name: str, listing: str) -> Tool:
    (cwd / f"{name}.s").write_text(listing.rstrip("\n") + "\n" + GNU_STACK)
    return tool(["as", f"{name}.s", "-o", f"{name}.o"], cwd)


def localize(cwd: Path, obj: str) -> Tool:
    # A candidate that defines strcmp or main can then neither interpose on the harness nor clash with it.
    return tool(["objcopy", "--keep-global-symbol=func0", obj], cwd)


def link(cwd: Path, objs: list[str], out: str, extra: tuple[str, ...] = ()) -> Tool:
    return tool(["gcc", "-pie", *extra, *objs, "-o", out, "-lm"], cwd)


UNSHARE = ("unshare", "--user", "--net", "--")


@cache
def network_isolated() -> bool:
    """Whether binaries run without network: the host allows an unprivileged user+net namespace."""
    try:
        return subprocess.run([*UNSHARE, "true"], check=False, capture_output=True).returncode == 0
    except OSError:
        return False


def run(exe: Path, timeout: float, *, isolate: bool, asan: bool = False) -> Exec:
    """Run `exe` from a fresh empty directory with no input, no stderr, and stdout captured to a report.

    `isolate` adds a user+net namespace when the host allows one: needed for untrusted code, but it costs ~13 ms a run.
    """
    sandbox = _limits(timeout, 1 << 20, None if asan else GIB, fork=False)
    sandbox += list(UNSHARE) if isolate and network_isolated() else []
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
