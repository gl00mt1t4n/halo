"""Deterministic System V AMD64 ABI scratchpad generator for C decompilation SFT rows."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

INT_REGS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
FP_REGS = ("xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7")
_FUNC0_SIG = re.compile(r"([A-Za-z_][\w\s\*]*?)\bfunc0\s*\(([^)]*)\)\s*\{")
_FLOAT_TYPE = re.compile(r"\b(float|double)\b")
_FENCE_C = re.compile(r"```c\n(.*?)```", re.DOTALL)


def _is_float_arg(arg: str) -> bool:
    return bool(_FLOAT_TYPE.search(arg)) and "*" not in arg and "[" not in arg


def abi_summary(c_code: str) -> str | None:
    """Derive a concise System V AMD64 ABI register map from a C `func0` definition."""
    match = _FUNC0_SIG.search(c_code)
    if not match:
        return None
    ret_type = " ".join(match.group(1).split())
    params_raw = match.group(2).strip()
    int_i = fp_i = stack_i = 0
    mapped: list[str] = []
    if params_raw and params_raw != "void":
        for raw_arg in params_raw.split(","):
            arg = " ".join(raw_arg.strip().split())
            if not arg or arg == "...":
                continue
            if _is_float_arg(arg):
                reg = FP_REGS[fp_i] if fp_i < len(FP_REGS) else f"stack{stack_i}"
                fp_i += 1
            elif int_i < len(INT_REGS):
                reg = INT_REGS[int_i]
                int_i += 1
            else:
                reg = f"stack{stack_i}"
                stack_i += 1
            mapped.append(f"{reg}={arg}")
    if ret_type == "void":
        ret_str = "void"
    elif _is_float_arg(ret_type):
        ret_str = f"xmm0={ret_type}"
    else:
        ret_str = f"rax={ret_type}"
    args_str = ", ".join(mapped) if mapped else "none"
    return f"ABI: {args_str} -> {ret_str}"


def add_abi_to_sft_file(src: Path, out: Path) -> dict[str, int]:
    """Prepend the deterministic `ABI: ...` line before the ```c block in every assistant message."""
    rows: list[dict[str, Any]] = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    tagged = 0
    for row in rows:
        asst = row["messages"][-1]["content"]
        block = _FENCE_C.search(asst)
        code = block.group(1) if block else asst
        line = abi_summary(code)
        if line and not asst.startswith("ABI:"):
            row["messages"][-1]["content"] = f"{line}\n{asst}"
            tagged += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return {"total": len(rows), "tagged": tagged}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.abi")
    parser.add_argument("src", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    stats = add_abi_to_sft_file(args.src, args.out)
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
