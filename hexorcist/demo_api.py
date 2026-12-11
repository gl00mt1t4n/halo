"""Scale-to-zero Modal FastAPI backend for the Hexorcist-3B live interactive demo.

Deploy once:
  modal deploy hexorcist/demo_api.py

Architecture:
  - CPU ASGI container (`api`) serves `/health`, `/presets`, and `/decompile` (gcc -S + seccomp Grader).
  - H100 GPU class (`DecompilerEngine`, scales to zero after 5 min idle) holds both
    Base Ministral-3-3B and Hexorcist-3B (`Full-FT v5-ABI`, `checkpoint-424`) in BF16.
"""

import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, cast

import modal

from hexorcist import asm, grader, tasks, toolchain

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
BASE_REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
HEXORCIST_DIR = "/mnt/hx/checkpoints/full-sft-v5-abi-ministral3-3b-decompile"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS: dict[str, str] = {
    "gpt-oss": "openai/gpt-oss-20b",
    "qwen": "qwen/qwen3-coder-30b-a3b-instruct",
}
CHAT_SYSTEM_BASE = "You are an x86-64 reverse-engineering and C systems assistant. Be concise, direct, and technical."
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("hexorcist-demo")
volume = modal.Volume.from_name("hexorcist", create_if_missing=False, version=2)

gpu_image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/opt/hx",
            "HF_HOME": "/mnt/hx/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(ROOT / "hexorcist", "/opt/hx/hexorcist", ignore=[".venv", "**/__pycache__", "tests"])
)

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "binutils")
    .pip_install("fastapi[standard]>=0.115.0", "pydantic>=2.0.0")
    .env({"PYTHONPATH": "/opt/hx"})
    .add_local_dir(ROOT / "hexorcist", "/opt/hx/hexorcist", ignore=[".venv", "**/__pycache__", "tests"])
)

STD_PRELUDE = (
    "#include <assert.h>\n"
    "#include <stdbool.h>\n"
    "#include <stddef.h>\n"
    "#include <stdint.h>\n"
    "#include <stdio.h>\n"
    "#include <stdlib.h>\n"
    "#include <string.h>\n"
    "#include <math.h>\n"
)

PRESETS: list[dict[str, Any]] = [
    {
        "id": "vault_pin",
        "category": "crackme",
        "title": "Secret Vault Lock",
        "subtitle": "Recover the hidden two-number vault code (a, b) from stripped x86-64.",
        "opt": "O0",
        "signature": "extern int func0(int a, int b);",
        "checks": 4,
        "c_code": (
            "int func0(int a, int b) {\n"
            "    if (a < 10 || b < 10) return 0;\n"
            "    return (a * 3 + b) == 137 && (a - b) == 15;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    assert(func0(38, 23) == 1);\n"
            "    assert(func0(38, 22) == 0);\n"
            "    assert(func0(10, 10) == 0);\n"
            "    assert(func0(5, 5) == 0);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "arcade_bonus",
        "category": "crackme",
        "title": "Rigged Arcade Score",
        "subtitle": "Expose the hidden +500 cheat bonus buried inside the score calculator.",
        "opt": "O0",
        "signature": "extern int func0(int score, int combo);",
        "checks": 4,
        "c_code": (
            "int func0(int score, int combo) {\n"
            "    int total = score * (combo + 1);\n"
            "    if (score >= 100 && combo == 3) total += 500;\n"
            "    return total;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    assert(func0(100, 3) == 900);\n"
            "    assert(func0(99, 3) == 396);\n"
            "    assert(func0(50, 2) == 150);\n"
            "    assert(func0(120, 3) == 980);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "cipher_decode",
        "category": "crackme",
        "title": "Hidden Message Decoder",
        "subtitle": "Decompile the XOR checksum decoder to verify the secret payload.",
        "opt": "O0",
        "signature": "extern int func0(const int *enc, int n, int key);",
        "checks": 4,
        "c_code": (
            "int func0(const int *enc, int n, int key) {\n"
            "    int sum = 0;\n"
            "    for (int i = 0; i < n; i++) {\n"
            "        sum += (enc[i] ^ key);\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    int a[4] = {72 ^ 42, 69 ^ 42, 88 ^ 42, 79 ^ 42};\n"
            "    assert(func0(a, 4, 42) == 308);\n"
            "    assert(func0(a, 2, 42) == 141);\n"
            "    assert(func0(a, 0, 42) == 0);\n"
            "    assert(func0(a, 1, 42) == 72);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "binary_search",
        "category": "roundtrip",
        "title": "Binary Search (-O2)",
        "subtitle": "Pointer + index bounds recovery with System V AMD64 ABI trace.",
        "opt": "O2",
        "signature": "extern int func0(const int *arr, int n, int target);",
        "checks": 4,
        "c_code": (
            "int func0(const int *arr, int n, int target) {\n"
            "    int lo = 0, hi = n - 1;\n"
            "    while (lo <= hi) {\n"
            "        int mid = lo + (hi - lo) / 2;\n"
            "        if (arr[mid] == target) return mid;\n"
            "        if (arr[mid] < target) lo = mid + 1;\n"
            "        else hi = mid - 1;\n"
            "    }\n"
            "    return -1;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    int a[6] = {2, 5, 9, 14, 21, 33};\n"
            "    assert(func0(a, 6, 14) == 3);\n"
            "    assert(func0(a, 6, 2) == 0);\n"
            "    assert(func0(a, 6, 33) == 5);\n"
            "    assert(func0(a, 6, 10) == -1);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "max_subarray",
        "category": "roundtrip",
        "title": "Max Subarray / Kadane (-O2)",
        "subtitle": "Dynamic programming loop compiled at gcc -O2 with conditional moves.",
        "opt": "O2",
        "signature": "extern int func0(const int *a, int n);",
        "checks": 4,
        "c_code": (
            "int func0(const int *a, int n) {\n"
            "    int best = a[0], cur = a[0];\n"
            "    for (int i = 1; i < n; i++) {\n"
            "        cur = (cur + a[i] > a[i]) ? (cur + a[i]) : a[i];\n"
            "        if (cur > best) best = cur;\n"
            "    }\n"
            "    return best;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    int a[6] = {-2, 1, -3, 4, -1, 5};\n"
            "    int b[3] = {-5, -2, -8};\n"
            "    assert(func0(a, 6) == 8);\n"
            "    assert(func0(b, 3) == -2);\n"
            "    assert(func0(a, 1) == -2);\n"
            "    assert(func0(a, 4) == 4);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "count_char",
        "category": "roundtrip",
        "title": "String Char Counter (-O2)",
        "subtitle": "Null-terminated C string pointer scan at gcc -O2.",
        "opt": "O2",
        "signature": "extern int func0(const char *s, char target);",
        "checks": 4,
        "c_code": (
            "int func0(const char *s, char target) {\n"
            "    int n = 0;\n"
            "    for (int i = 0; s[i] != 0; i++) {\n"
            "        if (s[i] == target) n++;\n"
            "    }\n"
            "    return n;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            '    assert(func0("hexorcist", 104) == 1);\n'
            '    assert(func0("banana", 97) == 3);\n'
            '    assert(func0("", 97) == 0);\n'
            '    assert(func0("zzzz", 122) == 4);\n'
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "gcd_euclid",
        "category": "roundtrip",
        "title": "Euclidean GCD (-O2)",
        "subtitle": "Modulo loop compiled with x86-64 idivl instructions at -O2.",
        "opt": "O2",
        "signature": "extern int func0(int a, int b);",
        "checks": 4,
        "c_code": (
            "int func0(int a, int b) {\n"
            "    while (b != 0) {\n"
            "        int t = a % b;\n"
            "        a = b;\n"
            "        b = t;\n"
            "    }\n"
            "    return a;\n"
            "}\n"
        ),
        "tests": (
            "int main(void) {\n"
            "    assert(func0(48, 18) == 6);\n"
            "    assert(func0(100, 25) == 25);\n"
            "    assert(func0(17, 13) == 1);\n"
            "    assert(func0(0, 9) == 9);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
]


def _load_all_presets() -> list[dict[str, Any]]:
    candidates = [
        Path(__file__).resolve().parent / "demo_problems.json",
        Path("/opt/hx/hexorcist/demo_problems.json"),
    ]
    extra_path = next((p for p in candidates if p.exists()), None)
    extra: list[dict[str, Any]] = json.loads(extra_path.read_text()) if extra_path else []
    seen = {p["id"] for p in PRESETS}
    return [*PRESETS, *(item for item in extra if item["id"] not in seen)]


ALL_PRESETS = _load_all_presets()
PRESET_MAP = {p["id"]: p for p in ALL_PRESETS}


def _parse_reply(raw: str) -> tuple[str, str]:
    """Extract optional ABI scratchpad line and C code block from a model reply."""
    abi_line = ""
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("ABI:"):
            abi_line = stripped
            break
    code = grader.extract(raw, grader.DECOMPILE_FENCES).strip()
    return abi_line, code


def _compile_to_asm(c_code: str, opt: tasks.Opt) -> tuple[str | None, str]:
    """Compile C source to cleaned x86-64 assembly using Hexorcist's pinned gcc flags."""
    with tempfile.TemporaryDirectory(prefix="hx-demo-") as tmp:
        cwd = Path(tmp)
        (cwd / "answer.c").write_text(f"{STD_PRELUDE}\n{c_code}\n")
        built = toolchain.tool(
            ["gcc", "-S", f"-{opt}", *toolchain.FLAGS, "answer.c", "-o", "answer.s"],
            cwd,
            timeout=5.0,
        )
        if not built.ok:
            return None, built.output.strip()
        listing = asm.clean((cwd / "answer.s").read_text(errors="replace"))
        if not listing or "func0:" not in listing:
            return None, "Compiled assembly did not define func0:"
        return listing, ""


def _infer_signature(c_code: str) -> str:
    """Extract an `extern <sig>;` prototype for func0 from C source if not supplied."""
    match = re.search(r"([A-Za-z_][\w\s\*]*\bfunc0\s*\([^)]*\))", c_code)
    if not match:
        return "extern int func0(int x);"
    sig = " ".join(match.group(1).split())
    return f"extern {sig};"


def _grade_candidate(  # noqa: PLR0913 - grading inputs
    raw: str,
    asm_ref: str,
    opt: tasks.Opt,
    *,
    c_ref: str | None,
    tests: str | None,
    signature: str | None,
    checks: int,
) -> dict[str, Any]:
    """Compile candidate C, compute recompiled assembly similarity, and run seccomp tests if provided."""
    abi_line, c_code = _parse_reply(raw)
    recompiled_asm, comp_err = _compile_to_asm(c_code, opt) if c_code else (None, "No C code block emitted")
    sim = round(asm.similarity(asm_ref, recompiled_asm), 4) if recompiled_asm else 0.0

    if not c_code:
        return {
            "abi": abi_line,
            "c_code": "",
            "compiled": False,
            "outcome": "no_code",
            "checks_passed": 0,
            "checks_total": checks,
            "asm_similarity": 0.0,
            "feedback": "No ```c code block found in reply.",
        }

    if tests and c_ref:
        src = tasks.Source(
            id="demo/live",
            origin="demo",
            license="CC0-1.0",
            prelude=STD_PRELUDE,
            function=c_ref,
            tests=tests,
        )
        sig = signature or _infer_signature(c_ref)
        num_checks = checks or tests.count("assert(")
        rec = tasks.Record(
            task=tasks.Task(id="demo/live", kind="decompile", split="dev", opt=opt, asm=asm_ref, failure=None),
            secret=tasks.Secret(
                source=src,
                signature=sig,
                checks=num_checks,
                visible_through=0,
                reference=asm_ref,
                mutation=None,
                toolchain=toolchain.identity(),
            ),
        )
        with grader.Grader() as g:
            verdict = g.grade(rec, raw)
        return {
            "abi": abi_line,
            "c_code": c_code,
            "compiled": verdict.outcome is not grader.Outcome.BUILD_FAILED,
            "outcome": verdict.outcome.value,
            "checks_passed": verdict.passed,
            "checks_total": num_checks,
            "asm_similarity": sim,
            "feedback": verdict.feedback,
        }

    return {
        "abi": abi_line,
        "c_code": c_code,
        "compiled": recompiled_asm is not None,
        "outcome": "compiled" if recompiled_asm is not None else "build_failed",
        "checks_passed": 0,
        "checks_total": 0,
        "asm_similarity": sim,
        "feedback": "" if recompiled_asm is not None else comp_err[:300],
    }


def _build_chat_messages(messages: list[dict[str, str]], context_asm: str = "") -> list[dict[str, str]]:
    sys_prompt = CHAT_SYSTEM_BASE
    if context_asm.strip():
        sys_prompt += f"\n\nCurrent compiled x86-64 assembly for func0:\n```asm\n{context_asm.strip()[:4000]}\n```"
    return [{"role": "system", "content": sys_prompt}, *messages[-8:]]


def _build_decompile_messages(asm_text: str, opt: str) -> list[dict[str, str]]:
    opt_val = cast("tasks.Opt", opt if opt in ("O0", "O1", "O2", "O3") else "O2")
    task = tasks.Task(id="demo/live", kind="decompile", split="dev", opt=opt_val, asm=asm_text, failure=None)
    return [
        {"role": "system", "content": tasks.SYSTEM_PROMPT},
        {"role": "user", "content": tasks.prompt(task)},
    ]


def _call_openrouter(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Call OpenRouter Chat Completions API for live comparison baselines."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        msg = "OPENROUTER_API_KEY is not configured on the demo backend."
        raise RuntimeError(msg)
    payload = json.dumps(
        {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://hexorcist.lovable.app",
            "X-Title": "Hexorcist-3B Arena",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:  # noqa: S310 - pinned HTTPS OpenRouter endpoint
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        msg = f"OpenRouter HTTP {exc.code}: {detail}"
        raise RuntimeError(msg) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    choices = body.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    raw = str(message.get("content") or "").strip()
    usage = body.get("usage") or {}
    return {
        "raw": raw,
        "tokens": int(usage.get("completion_tokens") or 0),
        "latency_ms": elapsed_ms,
    }


@app.cls(
    image=gpu_image,
    gpu="H100",
    cpu=4,
    memory=32768,
    volumes={"/mnt/hx": volume},
    scaledown_window=120,
    max_containers=1,
)
class DecompilerEngine:
    """Holds Base Ministral-3-3B and Hexorcist-3B in BF16 for sub-second side-by-side inference."""

    @modal.enter()
    def load(self) -> None:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        from hexorcist.eval import GenConfig, _load_model_and_tokenizer, resolve_checkpoint  # noqa: PLC0415

        base_path = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
        hx_path = resolve_checkpoint(HEXORCIST_DIR, "config.json")
        self.base_model, self.base_tok = _load_model_and_tokenizer(GenConfig(model=base_path))
        self.hx_model, self.hx_tok = _load_model_and_tokenizer(GenConfig(model=hx_path))

    def _generate_messages(
        self,
        model: Any,  # noqa: ANN401 - HF model loaded lazily inside container
        tok: Any,  # noqa: ANN401 - HF tokenizer loaded lazily inside container
        messages: list[dict[str, str]],
        max_new_tokens: int = 1024,
    ) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        t0 = time.perf_counter()
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(rendered, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen = out[0, inputs["input_ids"].shape[1] :]
        text = tok.decode(gen, skip_special_tokens=True)
        return {
            "raw": text,
            "tokens": int(gen.shape[0]),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }

    @modal.method()
    def decompile_pair(self, asm_text: str, opt: str) -> dict[str, Any]:
        messages = _build_decompile_messages(asm_text, opt)
        return {
            "base": self._generate_messages(self.base_model, self.base_tok, messages),
            "hexorcist": self._generate_messages(self.hx_model, self.hx_tok, messages),
        }

    @modal.method()
    def decompile_one(self, which: Literal["base", "hexorcist"], asm_text: str, opt: str) -> dict[str, Any]:
        messages = _build_decompile_messages(asm_text, opt)
        if which == "base":
            return self._generate_messages(self.base_model, self.base_tok, messages)
        return self._generate_messages(self.hx_model, self.hx_tok, messages)

    @modal.method()
    def chat_pair(self, messages: list[dict[str, str]], context_asm: str = "") -> dict[str, Any]:
        full = _build_chat_messages(messages, context_asm)
        return {
            "base": self._generate_messages(self.base_model, self.base_tok, full, max_new_tokens=512),
            "hexorcist": self._generate_messages(self.hx_model, self.hx_tok, full, max_new_tokens=512),
        }

    @modal.method()
    def chat_one(
        self,
        which: Literal["base", "hexorcist"],
        messages: list[dict[str, str]],
        context_asm: str = "",
    ) -> dict[str, Any]:
        full = _build_chat_messages(messages, context_asm)
        if which == "base":
            return self._generate_messages(self.base_model, self.base_tok, full, max_new_tokens=512)
        return self._generate_messages(self.hx_model, self.hx_tok, full, max_new_tokens=512)


@app.function(
    image=web_image,
    cpu=2,
    memory=2048,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("openrouter-secret")],
)
@modal.asgi_app()
def api() -> Any:  # noqa: ANN401, C901, PLR0915 - FastAPI ASGI factory with route handlers
    """FastAPI app with CORS for Lovable frontend."""
    from fastapi import FastAPI, HTTPException  # noqa: PLC0415
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
    from pydantic import BaseModel, Field  # noqa: PLC0415

    web = FastAPI(title="Hexorcist-3B Live Decompilation API", version="1.0.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class CompileRequest(BaseModel):
        c_code: str = Field(max_length=8000, description="C function defining func0")
        opt: Literal["O0", "O1", "O2", "O3"] = "O2"

    class ChatMessage(BaseModel):
        role: Literal["user", "assistant"]
        content: str = Field(min_length=1, max_length=2000)

    class ChatRequest(BaseModel):
        messages: list[ChatMessage] = Field(min_length=1, max_length=12)
        context_asm: str = Field(default="", max_length=16000)
        model: Literal["both", "ministral", "base", "hexorcist", "gpt-oss", "qwen"] = "both"

    class DecompileRequest(BaseModel):
        preset_id: str | None = Field(default=None, max_length=128, description="ID from GET /presets")
        c_code: str | None = Field(default=None, max_length=8000, description="Custom C function defining func0")
        tests: str | None = Field(default=None, max_length=8000, description="Optional main() with assert(...) checks")
        asm: str | None = Field(default=None, max_length=16000, description="Optional raw x86-64 assembly")
        opt: Literal["O0", "O1", "O2", "O3"] = "O2"
        left_model: Literal["ministral", "gpt-oss", "qwen"] = "ministral"

    @web.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "base_model": BASE_MODEL,
            "hexorcist_checkpoint": "full-sft-v5-abi/checkpoint-424",
            "toolchain": toolchain.identity(),
            "presets": len(ALL_PRESETS),
            "models": ["ministral", *OPENROUTER_MODELS.keys(), "hexorcist"],
        }

    @web.get("/presets")
    def list_presets() -> dict[str, Any]:
        return {"presets": ALL_PRESETS}

    @web.post("/compile")
    def compile_c(req: CompileRequest) -> dict[str, Any]:
        compiled_asm, err = _compile_to_asm(req.c_code, req.opt)
        if compiled_asm is None:
            return {"ok": False, "asm": "", "lines": 0, "error": err[:600]}
        return {"ok": True, "asm": compiled_asm, "lines": len(compiled_asm.splitlines()), "error": ""}

    @web.post("/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        if req.model in OPENROUTER_MODELS:
            try:
                out = _call_openrouter(
                    OPENROUTER_MODELS[req.model],
                    _build_chat_messages(msgs, req.context_asm),
                    max_tokens=512,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply_obj = {"reply": out["raw"], "latency_ms": out["latency_ms"]}
            return {"model": req.model, **reply_obj, "base": reply_obj}
        if req.model in ("ministral", "base"):
            out = DecompilerEngine().chat_one.remote("base", msgs, req.context_asm)
            reply_obj = {"reply": out["raw"], "latency_ms": out["latency_ms"]}
            return {"model": "ministral", **reply_obj, "base": reply_obj}
        if req.model == "hexorcist":
            out = DecompilerEngine().chat_one.remote("hexorcist", msgs, req.context_asm)
            reply_obj = {"reply": out["raw"], "latency_ms": out["latency_ms"]}
            return {"model": "hexorcist", **reply_obj, "hexorcist": reply_obj}
        pair = DecompilerEngine().chat_pair.remote(msgs, req.context_asm)
        return {
            "base": {"reply": pair["base"]["raw"], "latency_ms": pair["base"]["latency_ms"]},
            "hexorcist": {"reply": pair["hexorcist"]["raw"], "latency_ms": pair["hexorcist"]["latency_ms"]},
        }

    @web.post("/decompile")
    def decompile(req: DecompileRequest) -> dict[str, Any]:
        c_ref = req.c_code
        tests = req.tests
        signature: str | None = None
        checks = 0
        opt: tasks.Opt = req.opt

        if req.preset_id:
            preset = PRESET_MAP.get(req.preset_id)
            if preset is None:
                raise HTTPException(status_code=404, detail=f"Unknown preset_id: {req.preset_id}")
            c_ref = preset["c_code"] if c_ref is None else c_ref
            tests = preset["tests"] if tests is None else tests
            signature = preset["signature"]
            checks = int(preset["checks"])

        if req.asm:
            asm_text = req.asm.strip()
        elif c_ref:
            compiled_asm, err = _compile_to_asm(c_ref, opt)
            if compiled_asm is None:
                raise HTTPException(status_code=400, detail=f"C compilation failed: {err}")
            asm_text = compiled_asm
        else:
            raise HTTPException(status_code=400, detail="Provide preset_id, c_code, or asm")

        t0 = time.perf_counter()
        if req.left_model in OPENROUTER_MODELS:
            hx_future = DecompilerEngine().decompile_one.spawn("hexorcist", asm_text, opt)
            try:
                left_out = _call_openrouter(
                    OPENROUTER_MODELS[req.left_model],
                    _build_decompile_messages(asm_text, opt),
                    max_tokens=1024,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            hx_out = hx_future.get()
            pair = {"base": left_out, "hexorcist": hx_out}
        else:
            pair = DecompilerEngine().decompile_pair.remote(asm_text, opt)
        total_ms = round((time.perf_counter() - t0) * 1000)

        base_grade = _grade_candidate(
            pair["base"]["raw"],
            asm_text,
            opt,
            c_ref=c_ref,
            tests=tests,
            signature=signature,
            checks=checks,
        )
        hx_grade = _grade_candidate(
            pair["hexorcist"]["raw"],
            asm_text,
            opt,
            c_ref=c_ref,
            tests=tests,
            signature=signature,
            checks=checks,
        )
        return {
            "opt": opt,
            "asm": asm_text,
            "total_ms": total_ms,
            "left_model": req.left_model,
            "base": {**pair["base"], **base_grade},
            "hexorcist": {**pair["hexorcist"], **hx_grade},
        }

    return web
