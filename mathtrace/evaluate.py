"""Judged eval: an open CLIP model names each rendered drawing among all 345 categories, offline and keyless.

python -m mathtrace.evaluate --model PATH [--split test]   generate EVAL.samples drawings per category, then score
python -m mathtrace.evaluate --drawings FILE [--split test] score a JSON list of {"category", "text"} rows (API outputs)

The metric is the mean probability CLIP gives each drawing's true category, 0 for a drawing that is invalid or that a
two-way guard reads as written words. Runs in the Halo image (torch, transformers, peft, pillow). Tests need torch:
PYTHONPATH=. uv run --with torch --with transformers --project mathtrace pytest mathtrace/tests/test_evaluate.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPModel, CLIPProcessor

from mathtrace.config import EVAL, GRPO, LANG
from mathtrace.judge import image, valid
from mathtrace.lang import Canvas, Program
from mathtrace.prompts import SPLITS, categories, messages

CANVAS = Canvas(LANG.canvas_long, LANG.canvas_long)
LABELS = tuple(c for s in SPLITS for c in categories()[s])


class Clip:
    def __init__(self) -> None:
        self.model = CLIPModel.from_pretrained(EVAL.clip, revision=EVAL.clip_revision).eval()
        self.proc = CLIPProcessor.from_pretrained(EVAL.clip, revision=EVAL.clip_revision)
        with torch.no_grad():
            self.labels = self._text([f"a simple black line drawing of {c}" for c in LABELS])
            self.words = self._text([f'the word "{c}" written in capital letters' for c in LABELS])

    def _text(self, texts: list[str]) -> torch.Tensor:
        inputs = self.proc(text=texts, return_tensors="pt", padding=True)
        t = self.model.text_projection(self.model.text_model(**inputs).pooler_output)  # stable across versions
        return t / t.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def probs(self, texts: list[str], cats: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Each drawing's probability over LABELS, and the guard's probability that it is the written word."""
        out_p, out_w = [], []
        for i in range(0, len(texts), EVAL.batch):
            pixels = self.proc(
                images=[image(t).convert("RGB") for t in texts[i : i + EVAL.batch]], return_tensors="pt"
            )
            v = self.model.visual_projection(self.model.vision_model(**pixels).pooler_output)
            v = v / v.norm(dim=-1, keepdim=True)
            logits = self.model.logit_scale.exp() * v @ self.labels.T
            out_p.append(logits.softmax(-1).numpy())
            idx = torch.tensor([LABELS.index(c) for c in cats[i : i + EVAL.batch]])
            pair = torch.stack([(v * self.labels[idx]).sum(-1), (v * self.words[idx]).sum(-1)], -1)
            out_w.append((self.model.logit_scale.exp() * pair).softmax(-1)[:, 1].numpy())
        return np.concatenate(out_p), np.concatenate(out_w)


def score(rows: list[dict], clip: Clip) -> dict:
    """Metric with its 95% bootstrap CI over categories, plus diagnostics; rows gain "p" and "guard"."""
    texts, cats = [r["text"] for r in rows], [r["category"] for r in rows]
    p, words = clip.probs(texts, cats)
    true = np.array([LABELS.index(c) for c in cats])
    p_true = p[np.arange(len(rows)), true]
    rank = (p > p_true[:, None]).sum(1)
    ok = np.array([valid(t, r.get("finished", True)) for t, r in zip(texts, rows, strict=True)])
    guard = words > EVAL.guard
    metric = np.where(ok & ~guard, p_true, 0.0)
    for r, m, w in zip(rows, metric, words, strict=True):
        r["p"], r["guard"] = float(m), float(w)
    per_cat = np.array([metric[np.array(cats) == c].mean() for c in sorted(set(cats))])
    lo, hi = ci(per_cat)
    return {
        "metric": float(per_cat.mean()), "ci95": [lo, hi], "top1": float(((rank == 0) & ok & ~guard).mean()),
        "top5": float(((rank < 5) & ok & ~guard).mean()), "valid": float(ok.mean()), "guard": float(guard.mean()),
        "lines": float(np.mean([Program.parse(t, CANVAS).lines for t in texts])), "drawings": len(rows),
    }  # fmt: skip


def ci(values: np.ndarray) -> tuple[float, float]:
    """Seeded 95% bootstrap CI of the mean; for a paired gain pass per-category differences."""
    rng = np.random.default_rng(0)
    means = values[rng.integers(len(values), size=(EVAL.bootstrap, len(values)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(lo), float(hi)


def generate(model_path: str, cats: list[str]) -> list[dict]:
    """EVAL.samples drawings per category from a local or hub model, sampled at the GRPO temperature."""
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    torch.manual_seed(EVAL.seed)
    rows = []
    for c in cats:
        chat = tok.apply_chat_template(messages(c), add_generation_prompt=True, return_tensors="pt", return_dict=True)
        out = model.generate(
            **chat.to(model.device), do_sample=True, temperature=GRPO.temperature,
            max_new_tokens=LANG.max_new_tokens(LANG.k_max), num_return_sequences=EVAL.samples,
        )  # fmt: skip
        for seq in out[:, chat["input_ids"].shape[1] :]:
            finished = bool((seq == tok.eos_token_id).any() or (seq == tok.pad_token_id).any())
            rows.append({"category": c, "text": tok.decode(seq, skip_special_tokens=True), "finished": finished})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--drawings")
    ap.add_argument("--split", default="test", choices=SPLITS)
    ap.add_argument("--out", default="eval.json")
    a = ap.parse_args()
    cats = list(categories()[a.split])
    rows = json.loads(Path(a.drawings).read_text()) if a.drawings else generate(a.model, cats)
    result = score(rows, Clip())
    Path(a.out).write_text(json.dumps({"result": result, "rows": rows}, indent=1))
    print(json.dumps(result))  # noqa: T201
