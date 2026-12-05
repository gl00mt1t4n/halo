"""Teacher drawings for SFT: Nebius text models draw each prompt, the judge keeps the best one.

python -m mathtrace.teacher pilot   the kill-gate pilot (TEACHER.pilot train prompts, every teacher model)
python -m mathtrace.teacher full    every train prompt, stopping at TEACHER.usd_cap
Needs NEBIUS_API_KEY in the environment (set -a; . ./.env; set +a). Calls are logged and never repeated.
"""

import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from mathtrace import judge
from mathtrace.config import DATA, GATES, JUDGE, PRICES, TEACHER
from mathtrace.prompts import messages, subjects

LOG = DATA / "teacher.jsonl"
KEYWORDS = ("x", "y", "ellipse")
_lock = threading.Lock()


def clean(content: str) -> str:
    """The drawing lines of a reply, without fences or prose."""
    return "\n".join(ln.strip() for ln in content.splitlines() if ln.split()[:1] and ln.split()[0] in KEYWORDS)


def usd(model: str, usage: dict) -> float:
    price_in, price_out = PRICES[model]
    return (usage["prompt_tokens"] * price_in + usage["completion_tokens"] * price_out) / 1e6


def _logged() -> dict[tuple[str, str, str | None, int], dict]:
    rows = [json.loads(ln) for ln in LOG.read_text().splitlines()] if LOG.exists() else []
    return {(r["subject"], r["model"], r.get("effort"), r["i"]): r for r in rows}


def _draw(subject: str, model: str, effort: str | None, i: int) -> dict:
    extra = {"reasoning_effort": effort} if effort else {}
    out = judge.chat(model, messages(subject), TEACHER.max_tokens, TEACHER.temperature, **extra)
    choice = out["choices"][0]
    row = {"subject": subject, "model": model, "effort": effort, "i": i, "content": choice["message"]["content"] or "",
           "finished": choice["finish_reason"] == "stop", "usage": out["usage"]}  # fmt: skip
    with _lock, LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def draw(subject_list: list[str]) -> list[dict]:
    """TEACHER.n drawings per subject and teacher model, from the log when already drawn."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    done = _logged()
    jobs = [(s, m, TEACHER.effort, i) for s in subject_list for m in TEACHER.models for i in range(TEACHER.n)]
    with ThreadPoolExecutor(JUDGE.concurrency) as pool:
        return list(pool.map(lambda job: done.get(job) or _draw(*job), jobs))


def build(category_subjects: list[tuple[str, str]]) -> tuple[list[dict], dict]:
    """SFT rows (one per subject whose best drawing reaches TEACHER.keep) and a report with spend."""
    drawn = draw([s for _, s in category_subjects])
    for d in drawn:
        d["text"] = clean(d["content"])
        d["valid"] = judge.valid(d["text"], d["finished"])
    with ThreadPoolExecutor(JUDGE.concurrency) as pool:
        verdicts = list(pool.map(lambda d: judge.judged(d["subject"], d["text"]) if d["valid"] else None, drawn))
    for d, v in zip(drawn, verdicts, strict=True):
        d["score"] = v["score"] if v else 0
    best: dict[str, dict] = {}
    for d in drawn:
        if d["subject"] not in best or d["score"] > best[d["subject"]]["score"]:
            best[d["subject"]] = d
    category = {s: c for c, s in category_subjects}
    rows = [
        {
            "messages": [*messages(s), {"role": "assistant", "content": d["text"]}],
            "category": category[s],
            "subject": s,
            "teacher": d["model"],
            "score": d["score"],
        }  # fmt: skip
        for s, d in best.items()
        if d["score"] >= TEACHER.keep
    ]
    report = {"prompts": len(best), "kept": len(rows), "kept_share": len(rows) / len(best)}
    for m in TEACHER.models:
        mine = [d for d in drawn if d["model"] == m]
        report[m] = {
            "valid": sum(d["valid"] for d in mine) / len(mine),
            "mean_score": sum(d["score"] for d in mine) / len(mine),
            "kept_share": sum(1 for s in best if max(d["score"] for d in mine if d["subject"] == s) >= TEACHER.keep)
            / len(best),
            "usd": sum(usd(m, d["usage"]) for d in mine),
        }
    report["judge_usd"] = sum(usd(JUDGE.model, v["usage"]) for v in verdicts if v)
    report["usd"] = report["judge_usd"] + sum(report[m]["usd"] for m in TEACHER.models)
    return rows, report


def pilot() -> list[tuple[str, str]]:
    return random.Random(0).sample(subjects("train"), TEACHER.pilot)


if __name__ == "__main__":
    mode = sys.argv[1]
    chosen = pilot() if mode == "pilot" else subjects("train")
    rows, report = [], {}
    for start in range(0, len(chosen), 100):  # chunks, so the spend cap is checked as the run goes
        more, report = build(chosen[: start + 100])
        rows = more
        if mode == "full" and report["usd"] > TEACHER.usd_cap:
            break
    out = DATA / f"sft_{mode}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report["gate_pass"] = report["kept_share"] >= GATES.teacher_kept
    print(json.dumps(report, indent=1))  # noqa: T201
    judge.sheet([(f"{r['teacher'].split('/')[1]}: {r['subject']}", r["messages"][-1]["content"], r["score"])
                 for r in rows], f"/tmp/teacher_{mode}.png")  # fmt: skip
    print(out, f"/tmp/teacher_{mode}.png")  # noqa: T201
