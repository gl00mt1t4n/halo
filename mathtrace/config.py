"""MathTrace pipeline knobs: the only place numbers live. Halo training knobs live in recipes/*.yaml."""

from dataclasses import dataclass
from pathlib import Path

HALO_VERSION = "1.3.0"  # competition rule: stable 1.3.0 only
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
SAMPLE_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
GPU = "H100"
USD_CAP = 150.0  # total Modal spend before asking the user
DATA = Path(__file__).parents[1] / "data" / "mathtrace"  # gitignored
QWEN = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots"
QWEN_SNAPSHOT = QWEN / "cdbee75f17c01a7cc42f958dc650907174af0554"  # tokenizer for offline length checks


@dataclass(frozen=True, slots=True)
class Lang:
    """Output language: one Desmos curve per line, black ink on white paper."""

    canvas_long: int = 384  # the longer side spans 0..384 in unit pixels; y up, origin bottom-left
    curve_points: tuple[int, int] = (2, 4)  # a curve is the polynomial through these many points: up to a cubic
    density: int = 2  # render samples per px of a curve's L1 length; about 1% of the pixels it grazes stay blank
    probe: int = 64  # points of the coarse polyline that estimates a curve's length
    k_max: int = 64  # drawings of one subject took 12 to 25 lines in the Dec 4 prototype

    @property
    def max_line_tokens(self) -> int:
        """Longest valid line, a 4-point curve: keyword, every coordinate with its space, newline (a token per digit)."""
        digits = len(str(self.canvas_long))
        return 1 + 2 * self.curve_points[1] * (digits + 1) + 1

    def max_new_tokens(self, k: int) -> int:
        """Generation cap for budget k: the longest valid program plus its stop token."""
        return k * self.max_line_tokens + 1


@dataclass(frozen=True, slots=True)
class Prompts:
    """Subjects are QuickDraw's 345 categories (categories.txt), split by whole category."""

    seed: int = 0
    val: int = 25  # categories for gates
    test: int = 40  # categories for final numbers only
    styles: tuple[str, ...] = ("{}", "{}, simple", "{}, detailed", "{}, cartoon style")  # train only; val/test plain


@dataclass(frozen=True, slots=True)
class Judge:
    """Vision judge of a rendered drawing, on Nebius Token Factory's OpenAI-compatible API (key: NEBIUS_API_KEY)."""

    url: str = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    model: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017"  # Dec 5 calibration: Gemma scored scribbles 6, Nemotron ran out of tokens
    max_tokens: int = 4096  # reasoning judges think before the JSON; 2048 cut 1 in ~90 pilot replies
    grow: int = 1  # px of ink growth so 1 px lines survive the judge's resize
    concurrency: int = 16
    timeout_s: float = 180.0


@dataclass(frozen=True, slots=True)
class Teacher:
    """Nebius text models write SFT drawings; the judge keeps each prompt's best."""

    models: tuple[str, ...] = ("deepseek-ai/DeepSeek-V4.1-Flash-1017",)  # pilot: GLM-5.3-Flash kept 0 extra prompts
    n: int = 4  # drawings per prompt and model
    keep: int = 7  # judge score a drawing needs to become an SFT row
    temperature: float = 1.0
    max_tokens: int = 8192  # reasoning plus the drawing
    effort: str | None = "low"  # pilot: low kept 22 of 25 prompts for $0.44, default 20 of 25 for $0.68, 34% cut off
    pilot: int = 25  # train prompts in the kill-gate pilot
    usd_cap: float = 25.0  # the full teacher run stops here


# USD per million input and output tokens, Nebius Token Factory list prices on Dec 5
PRICES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "google/gemma-3-27b-it": (0.10, 0.30),
    "nvidia/Nemotron-3.5-Super-VL": (0.30, 0.90),
}


@dataclass(frozen=True, slots=True)
class Eval:
    """Judged eval: open CLIP over all categories, keyless and offline-rerunnable."""

    clip: str = "openai/clip-vit-large-patch14"
    clip_revision: str = "32bd64288804d66eefd0ccbe215aa642df71cc41"
    batch: int = 32
    guard: float = 0.5  # a drawing the two-way guard reads as written words above this scores 0
    samples: int = 4  # drawings per held-out category
    seed: int = 0
    bootstrap: int = 10_000  # resamples over categories for the 95% CI
    frontier_usd_cap: float = 10.0


@dataclass(frozen=True, slots=True)
class Grpo:
    rounds: int = 4
    prompts_per_round: int = 512  # fresh stills every round, one random k each
    group: int = 8
    temperature: float = 1.0


@dataclass(frozen=True, slots=True)
class Gates:
    """Pre-registered decision thresholds; PLAN.md section 5 says when each is read."""

    sft_valid_rate: float = 0.95
    sft_live_groups: float = 0.8  # share of sampled groups whose rewards differ: GRPO learns nothing otherwise
    round_min_gain: float = 0.005
    teacher_kept: float = 0.8  # share of pilot prompts that keep a drawing: the Dec 5 kill gate
    round_patience: int = 2


LANG = Lang()
PROMPTS = Prompts()
JUDGE = Judge()
TEACHER = Teacher()
EVAL = Eval()
GRPO = Grpo()
GATES = Gates()
