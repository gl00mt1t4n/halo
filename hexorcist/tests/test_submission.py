"""Competition submission rules, checked on everything changed since base_commit."""

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
MANIFEST = yaml.safe_load((ROOT / "competition/submission.yaml").read_text())
BASE = MANIFEST["base_commit"]
SECRET = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-or-v1-[0-9a-f]{64}|sk-(?:proj-)?[A-Za-z0-9_-]{32,}|\b(?:ak|as)-[A-Za-z0-9]{20,}"
    r"|\bv1\.[A-Za-z0-9_-]{40,}\.[A-Za-z0-9_-]{40,}"  # Nebius Token Factory
)
TRACK = re.compile(r"(opt|ft)-(gpt-oss|gemma|mistral|inkling|nemotron|hf|meta)")
FINAL_REQUIRED = (
    "track", "title", "description", "run.command", "run.hardware", "run.minutes",
    "result.metric", "result.baseline", "result.value", "result.repeats", "result.seed",
    "finetune.checkpoint", "finetune.recipe", "finetune.command", "finetune.dataset", "finetune.dataset_code",
    "finetune.eval_command", "finetune.eval_data", "finetune.post", "writeup",
)  # fmt: skip


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True, text=True).stdout


def is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def test_changed_files_fit_the_app_limits():
    sizes = [(ROOT / p).stat().st_size for p in git("diff", "--name-only", "--diff-filter=d", BASE).splitlines()]
    assert max(sizes, default=0) < 10 * 2**20
    assert sum(sizes) < 100 * 2**20


def test_no_symlinks_or_submodules():
    new_modes = {line.split()[1] for line in git("diff", "--raw", BASE).splitlines()}
    assert not new_modes & {"120000", "160000"}


def test_no_secrets_in_changes_or_history():
    assert not SECRET.search(git("diff", BASE) + git("log", "-p", "--format=", f"{BASE}..HEAD"))


def test_private_files_stay_untracked():
    assert not git("ls-files", ".env", ".omp")


def test_manifest_keeps_the_template_shape():
    # An unknown key, a quoted number or a wrong type makes the judges' reader reject the whole file.
    def check(ours: dict[str, Any], template: dict[str, Any], where: str) -> None:
        for key, value in ours.items():
            assert key in template, f"{where}{key}: not in the template"
            ref = template[key]
            if key == "extra":
                assert all(isinstance(v, str) for v in value.values()), f"{where}extra: values must be strings"
            elif isinstance(ref, dict):
                check(value, ref, f"{where}{key}.")
            elif ref is None or is_number(ref):
                assert value is None or is_number(value), f"{where}{key}: must be a number"
            else:
                assert isinstance(value, type(ref)), f"{where}{key}: must be {type(ref).__name__}"

    check(MANIFEST, yaml.safe_load(git("show", f"{BASE}:competition/submission.yaml")), "")
    assert not MANIFEST["track"] or TRACK.fullmatch(MANIFEST["track"])


def test_final_manifest_is_complete():
    if not MANIFEST["final_review"]:
        pytest.skip("final_review is false")

    def lookup(dotted: str) -> object:
        doc = MANIFEST
        for part in dotted.split("."):
            doc = doc[part]
        return doc

    assert [f for f in FINAL_REQUIRED if lookup(f) in ("", None, [])] == []
    assert not MANIFEST["partner_tracks"] or MANIFEST["partner"]["used"]
