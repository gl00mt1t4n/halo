"""MathTrace pipeline knobs: the only place numbers live. Halo training knobs live in recipes/*.yaml."""

from dataclasses import dataclass

HALO_VERSION = "1.3.0"  # competition rule: stable 1.3.0 only
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
SAMPLE_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
GPU = "H100"
USD_CAP = 150.0  # total Modal spend before asking the user


@dataclass(frozen=True, slots=True)
class Lang:
    """Output language: one filled shape per line, painted in order over the prompt's background tone."""

    tones: tuple[str, ...] = ("black", "white")  # v2 appends "gray"
    shapes: tuple[str, ...] = ("poly", "ellipse", "super")  # "super" is on probation (Gates.super_*)
    canvas_long: int = 256  # integer coordinates on the longer side; y up, origin bottom-left
    poly_corners: tuple[int, int] = (3, 8)  # the corner cap is what keeps k honest
    angle_step_deg: int = 7  # the angle field is a step number
    angle_steps: int = 26
    super_n: tuple[float, ...] = (0.5, 1.0, 1.5, 3.0, 4.0, 8.0)  # the n field indexes this; n=2 is `ellipse`
    k_max: int = 128

    @property
    def max_line_tokens(self) -> int:
        """Longest valid line: keyword, every corner coordinate with its space, tone, newline (a token per digit)."""
        digits = len(str(self.canvas_long - 1))
        return 1 + 2 * self.poly_corners[1] * (digits + 1) + 2

    def max_new_tokens(self, k: int) -> int:
        """Generation cap for budget k: the longest valid program plus its stop token."""
        return k * self.max_line_tokens + 1


@dataclass(frozen=True, slots=True)
class Render:
    curve_points: int = 64  # outline samples per (super)ellipse: under 0.2 px error at radius 128


@dataclass(frozen=True, slots=True)
class Stencil:
    blur: int = 3  # Gaussian kernel, applied after resizing to Lang.canvas_long
    clean: int = 3  # open+close kernel: drops 1-2 px specks and pinholes
    levels: int = 2  # tones from one global threshold; v2 uses 3


@dataclass(frozen=True, slots=True)
class Trace:
    eps: float = 0.5  # outline simplification tolerance in px, raised until the prompt fits
    eps_growth: float = 1.25
    input_tokens: int = 3000  # reading is far cheaper than writing, so detail goes here
    system_tokens: int = 512  # fixed language spec plus the header line
    min_region_px: int = 4

    @property
    def prompt_tokens(self) -> int:
        """Largest prompt the model reads."""
        return self.input_tokens + self.system_tokens


@dataclass(frozen=True, slots=True)
class Synth:
    train_rows: int = 20_000
    val_rows: int = 512
    llm_share: float = 0.3  # scenes written by an open model on Nebius Token Factory; the rest are random
    shape_mix: tuple[float, ...] = (0.4, 0.4, 0.2)  # random scenes, aligned with Lang.shapes
    half_extent: tuple[int, int] = (2, 96)  # log-uniform shape size, drawn largest first
    min_visible_px: int = 8  # shapes that later ones fully cover are pruned from the answer


@dataclass(frozen=True, slots=True)
class Frames:
    scene_cut: float = 0.3  # ffmpeg scene-change score that starts a new frame
    per_film: int = 256
    min_minority: float = 0.05  # drop near-blank stencils
    dedup_bits: int = 6  # dHash distance treated as the same frame, checked across all splits


@dataclass(frozen=True, slots=True)
class Source:
    title: str
    license: str  # verify on the film's source page before downloading
    split: str


LICENSES = frozenset({"CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0", "PD-US"})
SOURCES = (
    Source("Sintel", "CC-BY-3.0", "train"),
    Source("Big Buck Bunny", "CC-BY-3.0", "train"),
    Source("Spring", "CC-BY-4.0", "train"),
    Source("Coffee Run", "CC-BY-4.0", "train"),
    Source("Agent 327: Operation Barbershop", "CC-BY-4.0", "train"),
    Source("Hero", "CC-BY-4.0", "train"),
    Source("Superman: The Mechanical Monsters", "PD-US", "train"),
    Source("Gulliver's Travels (1939)", "PD-US", "train"),
    Source("Sprite Fright", "CC-BY-4.0", "val"),
    Source("Superman: The Bulleteers", "PD-US", "val"),
    Source("Wing It!", "CC-BY-4.0", "test"),
    Source("Charge", "CC-BY-4.0", "test"),
    Source("Elephants Dream", "CC-BY-2.5", "test"),
    Source("Steamboat Willie", "PD-US", "test"),
)


@dataclass(frozen=True, slots=True)
class Stills:
    """AI-generated flat-shaded stills: the anime look, and ours to publish."""

    train: int = 1024
    test: int = 32  # held-out subjects
    style: str = "flat cel-shaded 2D animation film still, bold simple shapes, strong light and dark contrast"


@dataclass(frozen=True, slots=True)
class Search:
    candidates: int = 64  # random shapes tried per added line, centred on the largest error
    refine: int = 32  # hill-climbing mutations of the best candidate


@dataclass(frozen=True, slots=True)
class Grpo:
    rounds: int = 4
    prompts_per_round: int = 512  # fresh stills every round, one random k each
    group: int = 8
    temperature: float = 1.0


@dataclass(frozen=True, slots=True)
class Eval:
    k_grid: tuple[int, ...] = (4, 8, 16, 32, 64, 128)  # log-spaced, so its mean is the area under the curve
    val_real: int = 64  # gating set, val films
    test_real: int = 128  # final numbers only, test films
    judged_images: int = 48  # the eval_command judges rerun three times per model
    judged_k: tuple[int, ...] = (8, 32, 128)
    frontier: tuple[str, ...] = (
        "anthropic/claude-sonnet-5.5",
        "google/gemini-4-neon",
        "deepseek/deepseek-v4.1-flash",
    )
    frontier_images: int = 32
    frontier_usd_cap: float = 10.0


@dataclass(frozen=True, slots=True)
class Gates:
    """Pre-registered decision thresholds; PLAN.md section 5 says when each is read."""

    super_auc_gain: float = 0.01
    super_min_usage: float = 0.03
    super_max_invalid_ratio: float = 2.0
    sft_valid_rate: float = 0.95
    sft_live_groups: float = 0.8  # share of sampled groups whose rewards differ: GRPO learns nothing otherwise
    round_min_gain: float = 0.005
    round_patience: int = 2
    v2_min_gain: float = 0.02
    thumbnail_trigger: float = 0.10
    small_region_recall: float = 0.5


LANG = Lang()
RENDER = Render()
STENCIL = Stencil()
TRACE = Trace()
SYNTH = Synth()
FRAMES = Frames()
STILLS = Stills()
SEARCH = Search()
GRPO = Grpo()
EVAL = Eval()
GATES = Gates()
