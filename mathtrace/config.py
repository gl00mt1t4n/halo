"""MathTrace pipeline knobs: the only place numbers live. Halo training knobs live in recipes/*.yaml."""

from dataclasses import dataclass
from pathlib import Path

HALO_VERSION = "1.3.0"  # competition rule: stable 1.3.0 only
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
SAMPLE_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
GPU = "H100"
USD_CAP = 150.0  # total Modal spend before asking the user
DATA = Path(__file__).parents[1] / "data" / "mathtrace"  # gitignored


@dataclass(frozen=True, slots=True)
class Lang:
    """Output language: one Desmos curve per line, black ink on white paper."""

    canvas_long: int = 384  # the longer side spans 0..384 in unit pixels; y up, origin bottom-left
    curve_points: tuple[int, int] = (2, 4)  # a curve is the polynomial through these many points: up to a cubic
    density: int = 2  # render samples per px of a curve's L1 length; about 1% of the pixels it grazes stay blank
    probe: int = 64  # points of the coarse polyline that estimates a curve's length
    k_max: int = 128

    @property
    def max_line_tokens(self) -> int:
        """Longest valid line, a 4-point curve: keyword, every coordinate with its space, newline (a token per digit)."""
        digits = len(str(self.canvas_long))
        return 1 + 2 * self.curve_points[1] * (digits + 1) + 1

    def max_new_tokens(self, k: int) -> int:
        """Generation cap for budget k: the longest valid program plus its stop token."""
        return k * self.max_line_tokens + 1


@dataclass(frozen=True, slots=True)
class Stencil:
    blur: int = 3  # Gaussian kernel before the dark/light threshold, applied after resizing to Lang.canvas_long
    clean: int = 3  # open+close kernel: drops 1-2 px specks and pinholes from the dark areas
    ink_block: int = 9  # ink is a pixel darker than the mean of this window by ink_offset
    ink_offset: int = 12
    ink_open: int = 2  # open kernel: drops 1 px ink noise
    min_detail_px: int = 3  # thinned ink lines shorter than this are noise


@dataclass(frozen=True, slots=True)
class Score:
    spacing: int = 6  # hatch spacing: a line every `spacing` px reads as fully dark
    near: float = 1.5  # a drawn line within `near` px of a target line gets full credit, beyond `far` none
    far: float = 6.0
    cell: int = 8  # tone is compared on cell x cell blocks
    weights: tuple[float, float, float] = (0.3, 0.3, 0.4)  # tone, outline, detail
    feature_px: int = 40  # a detail feature (connected ink line) counts with weight min(size, feature_px)


@dataclass(frozen=True, slots=True)
class Trace:
    input_tokens: int = 3000  # reading is far cheaper than writing, so detail goes here
    system_tokens: int = 512  # fixed language spec plus the header line

    @property
    def prompt_tokens(self) -> int:
        """Largest prompt the model reads."""
        return self.input_tokens + self.system_tokens


@dataclass(frozen=True, slots=True)
class Frames:
    every_s: float = 2.0  # sampling interval; the shortest val/test film (Wing It!, 238 s) still yields 119 frames
    per_film: int = 384  # caps the long films (Gulliver) so one film cannot dominate a split
    min_minority: float = 0.05  # drop near-blank targets: dark share below this or above 1 minus it
    dedup_bits: int = 6  # dHash distance treated as the same frame, checked across all splits
    long_side: int = 512  # ffmpeg downscale, above Lang.canvas_long so the target resize still averages pixels
    bars: int = 24  # brightest value a letterbox bar shows in any frame of its film; codec noise stays below


@dataclass(frozen=True, slots=True)
class Source:
    title: str
    license: str
    split: str
    page: str  # where the license was verified
    url: str  # smallest free download at least Frames.long_side wide


LICENSES = frozenset({"CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0", "PD-US"})
SOURCES = (
    Source(
        "Sintel",
        "CC-BY-3.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:Sintel_movie_4K.webm",
        "https://video.blender.org/download/web-videos/0eb052d0-fd51-43e6-aa33-ecdbf77a5d40-240.mp4",
    ),
    Source(
        "Big Buck Bunny",
        "CC-BY-3.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:Big_Buck_Bunny_4K.webm",
        "https://video.blender.org/download/web-videos/bf1f3fb5-b119-4f9f-9930-8e20e892b898-360.mp4",
    ),
    Source(
        "Spring",
        "CC-BY-4.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:Spring_-_Blender_Open_Movie.webm",
        "https://video.blender.org/download/web-videos/3d95fb3d-c866-42c8-9db1-fe82f48ccb95-240.mp4",
    ),
    Source(
        "Coffee Run",
        "CC-BY-4.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:Coffee_Run_-_Blender_Open_Movie-full_movie.webm",
        "https://video.blender.org/download/web-videos/ff8fe61b-026f-4f07-b66b-2a790d6f6ab1-240.mp4",
    ),
    Source(
        "Caminandes 3: Llamigos",
        "CC-BY-3.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:Caminandes_3_-_Llamigos_-_Blender_Animated_Short.webm",
        "https://video.blender.org/download/web-videos/23f3ef79-15dc-44c5-aa45-cf92e78a4509-360.mp4",
    ),
    Source(
        "Hero",
        "CC-BY-4.0",
        "train",
        "https://commons.wikimedia.org/wiki/File:HERO_-_Blender_Open_Movie-full_movie.webm",
        "https://video.blender.org/download/web-videos/3eb93cab-79a2-4fd5-a636-d42e5c59ddea-536.mp4",
    ),
    Source(
        "Superman: The Mechanical Monsters",
        "PD-US",
        "train",
        "https://commons.wikimedia.org/wiki/File:The_Mechanical_Monsters.webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/4/49/The_Mechanical_Monsters.webm/The_Mechanical_Monsters.webm.480p.vp9.webm",
    ),
    Source(
        "Gulliver's Travels (1939)",
        "PD-US",
        "train",
        "https://commons.wikimedia.org/wiki/File:Gulliver%27s_Travels_(1939).webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/b/bb/Gulliver%27s_Travels_%281939%29.webm/Gulliver%27s_Travels_%281939%29.webm.480p.vp9.webm",
    ),
    Source(
        "Sprite Fright",
        "CC-BY-4.0",
        "val",
        "https://commons.wikimedia.org/wiki/File:Sprite_Fright_-_Blender_Open_Movie-full_movie.webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/7/76/Sprite_Fright_-_Blender_Open_Movie-full_movie.webm/Sprite_Fright_-_Blender_Open_Movie-full_movie.webm.480p.vp9.webm",
    ),
    Source(
        "Superman: The Bulleteers",
        "PD-US",
        "val",
        "https://commons.wikimedia.org/wiki/File:The_Bulleteers.webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/3/3a/The_Bulleteers.webm/The_Bulleteers.webm.480p.vp9.webm",
    ),
    Source(
        "Wing It!",
        "CC-BY-4.0",
        "test",
        "https://commons.wikimedia.org/wiki/File:WING_IT!_-_Blender_Open_Movie-full_movie.webm",
        "https://video.blender.org/download/web-videos/bd0084a5-1d26-4816-ab5e-1bad9e2fb990-480.mp4",
    ),
    Source(
        "Charge",
        "CC-BY-4.0",
        "test",
        "https://commons.wikimedia.org/wiki/File:Charge_-_Blender_Open_Movie-full_movie.webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/7/7a/Charge_-_Blender_Open_Movie-full_movie.webm/Charge_-_Blender_Open_Movie-full_movie.webm.480p.vp9.webm",
    ),
    Source(
        "Elephants Dream",
        "CC-BY-2.5",
        "test",
        "https://commons.wikimedia.org/wiki/File:Elephants_Dream_(2006).webm",
        "https://video.blender.org/download/web-videos/cccc3e60-0291-4ecc-aa56-39b2e2c7d0d5-360.mp4",
    ),
    Source(
        "Steamboat Willie",
        "PD-US",
        "test",
        "https://commons.wikimedia.org/wiki/File:Steamboat_Willie_(1928)_by_Walt_Disney.webm",
        "https://upload.wikimedia.org/wikipedia/commons/transcoded/5/5f/Steamboat_Willie_%281928%29_by_Walt_Disney.webm/Steamboat_Willie_%281928%29_by_Walt_Disney.webm.480p.vp9.webm",
    ),
)


@dataclass(frozen=True, slots=True)
class Search:
    tols: tuple[float, ...] = (1.2, 3.0)  # max px a fitted curve may stray from its traced path: fine and coarse
    ellipse_min_px: int = 12  # traced paths this long also try an ellipse
    ellipse_tilt_deg: float = 12  # the fitted ellipse must be this close to upright: the language has no rotation
    ellipse_fit_px: float = 1.5  # mean px the path may stray from that ellipse
    ellipse_on_lines: float = 0.7  # mean line credit the drawn ellipse must earn: most of it lies on target lines


@dataclass(frozen=True, slots=True)
class Grpo:
    rounds: int = 4
    prompts_per_round: int = 512  # fresh stills every round, one random k each
    group: int = 8
    temperature: float = 1.0


@dataclass(frozen=True, slots=True)
class Eval:
    k_grid: tuple[int, ...] = (4, 8, 16, 32, 64, 128)  # log-spaced, so its mean is the area under the curve
    bootstrap: int = 10_000  # resamples over images for the 95% CI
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

    sft_valid_rate: float = 0.95
    sft_live_groups: float = 0.8  # share of sampled groups whose rewards differ: GRPO learns nothing otherwise
    round_min_gain: float = 0.005
    round_patience: int = 2


LANG = Lang()
STENCIL = Stencil()
SCORE = Score()
TRACE = Trace()
FRAMES = Frames()
SEARCH = Search()
GRPO = Grpo()
EVAL = Eval()
GATES = Gates()
