"""Illustration of a window of actions: a stack of WASD keypads, one per frame, with random keys pressed.

python simple_fps_state/scripts/action_window_figure.py [--frames 5] [--seed 3] [--direction left|right] [--unpressed]

The front keypad is the newest frame; older frames sit behind it, offset upward (to the left by default,
--direction right for up and to the right) and faded.
Pressed keys are filled. The presses are random (illustration only, not data). Writes
simple_fps_state/figures/action_window.{pdf,svg,png} with a transparent background, for use inside a
larger design figure.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEYS = (("W", 1, 1), ("A", 0, 0), ("S", 1, 0), ("D", 2, 0))   # letter, column, row (row 1 on top)
KEY, GAP, PAD = 1.0, 0.16, 0.26                                # key size, gap between keys, card padding
CARD_W, CARD_H = 3 * KEY + 2 * GAP + 2 * PAD, 2 * KEY + GAP + 2 * PAD


def fade(colour, amount: float):
    """Blend a colour toward white (amount 0 = unchanged, 1 = white)."""
    return tuple(c + (1 - c) * amount for c in to_rgb(colour))


def keypad(ax, x: float, y: float, pressed: set[str], amount: float, accent: str, ink: str, z: int) -> None:
    ax.add_patch(FancyBboxPatch((x, y), CARD_W, CARD_H, boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=fade("#F3F3F3", amount), edgecolor=fade("#8A8A8A", amount),
                                linewidth=0.8, zorder=z))
    for letter, col, row in KEYS:
        kx, ky = x + PAD + col * (KEY + GAP), y + PAD + row * (KEY + GAP)
        down = letter in pressed
        ax.add_patch(FancyBboxPatch((kx, ky), KEY, KEY, boxstyle="round,pad=0,rounding_size=0.16",
                                    facecolor=fade(accent if down else "white", amount),
                                    edgecolor=fade(accent if down else "#6E6E6E", amount),
                                    linewidth=0.9, zorder=z + 1))
        ax.text(kx + KEY / 2, ky + KEY / 2, letter, ha="center", va="center", fontsize=11, fontweight="bold",
                color=fade("white" if down else ink, amount), zorder=z + 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--press", type=float, default=0.35, help="probability that a key is pressed")
    parser.add_argument("--unpressed", action="store_true", help="draw every key unpressed")
    parser.add_argument("--accent", default="#1E1E1E", help="fill colour of pressed keys")
    parser.add_argument("--offset", type=float, default=0.55, help="shift between layers")
    parser.add_argument("--direction", choices=("left", "right"), default="left",
                        help="side the older frames stack toward (always upward)")
    parser.add_argument("--out", type=Path, default=REPO / "simple_fps_state" / "figures" / "action_window")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = []
    for _ in range(args.frames):
        pressed = {letter for letter, _, _ in KEYS if rng.random() < args.press}
        frames.append(pressed or {KEYS[rng.integers(len(KEYS))][0]})     # at least one key per frame
    if args.unpressed:
        frames = [set() for _ in frames]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})
    span = (args.frames - 1) * args.offset
    width, height = CARD_W + span, CARD_H + span
    fig = plt.figure(figsize=(width * 0.42, height * 0.42))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-0.05, width + 0.05)
    ax.set_ylim(-0.05, height + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    # oldest frame at the back (top), newest in front (bottom)
    for k, pressed in enumerate(frames):
        back = args.frames - 1 - k
        amount = 0.62 * back / max(args.frames - 1, 1)
        x = back * args.offset if args.direction == "right" else span - back * args.offset
        keypad(ax, x, back * args.offset, pressed, amount, args.accent, "#1E1E1E", z=10 * k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(suffix), transparent=True, bbox_inches="tight", pad_inches=0.02, **extra)
        print(f"wrote {args.out.with_suffix(suffix)}")
    print("pressed keys, oldest to newest:", ["".join(sorted(p, key="WASD".index)) for p in frames])


if __name__ == "__main__":
    main()
