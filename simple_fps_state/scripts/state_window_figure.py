"""Illustration of a window of states: a stack of top-down game-state cards, plus a separate card for t+1.

python simple_fps_state/scripts/state_window_figure.py [--frames 5] [--direction left|right]

Uses the same recorded scene as figures/transition.pdf (the kill picked by game_state_figures.py): the
stack holds frames t-4..t, newest in front, older ones offset upward and faded, matching
figures/action_window.pdf. The separate card is the model's prediction for t+1. Each card is a 9.5 m
square crop of the map with all four players (disc, view arrow; x = dead, dashed ring = airborne) and the
real shots fired on the way into that frame. Writes simple_fps_state/figures/state_window.{pdf,svg,png}
and state_next.{pdf,svg,png} with transparent backgrounds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state_figures as G  # noqa: E402
from game_state_figures import R  # noqa: E402

REPO = G.REPO
CARD = 1.45          # card side in inches
ROUND = 0.07         # corner radius, fraction of the card


def card(fig, rect, state, shots_in, previous, centre, half, amount: float, border: float = 0.8) -> None:
    """One state card at figure-fraction rect, faded toward white by `amount`."""
    ax = fig.add_axes(rect)
    G.draw_map(ax, spawns=False)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    for p in range(state.shape[0]):
        if shots_in[p]:
            G.draw_shot(ax, previous[p], float(state[p, R.YAW]))
    for p in range(state.shape[0]):
        G.draw_player(ax, state[p], G.PLAYER_COLOURS[p], arrow_length=1.3)
    shape = dict(boxstyle=f"round,pad=0,rounding_size={ROUND}", transform=ax.transAxes)
    background = FancyBboxPatch((0, 0), 1, 1, facecolor=G.FLOOR, edgecolor="none", zorder=-10, **shape)
    ax.add_patch(background)
    for artist in ax.get_children():
        if artist is not background and artist is not ax.patch:
            artist.set_clip_path(background)
        if getattr(artist, "arrow_patch", None) is not None:
            artist.arrow_patch.set_clip_path(background)
    ax.patch.set_visible(False)
    if amount > 0:
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, facecolor="white", edgecolor="none", alpha=amount, zorder=50,
                                    **shape))
    grey = tuple(c + (1 - c) * amount for c in (0.54, 0.54, 0.54))           # border, faded like the card
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, facecolor="none", edgecolor=grey, linewidth=border, zorder=51,
                                clip_on=False, **shape))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--direction", choices=("left", "right"), default="left")
    parser.add_argument("--offset", type=float, default=0.23, help="shift between cards in inches")
    parser.add_argument("--out-dir", type=Path, default=REPO / "simple_fps_state" / "figures")
    args = parser.parse_args()
    G.setup_style()
    plt.rcParams["svg.fonttype"] = "none"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, state = G.load_checkpoint(args.checkpoint, device)
    model.eval()
    episodes = G.load_split(REPO / state["config"]["data"]["root"], "test").to(device)
    episode, t, _, _, predicted, _ = G.pick_transition(model, episodes, device, inputs=args.frames)
    states = episodes.states[episode].cpu().numpy()
    shots = G.real_shots(states, episodes.actions[episode].cpu().numpy())
    frames = list(range(t - args.frames + 1, t + 1))
    centre, half = G.crop_of(np.concatenate([states[frames][..., [0, 2]].reshape(-1, 2), predicted[:, [0, 2]]]))
    print(f"test episode {episode}, frames {frames[0]}..{t}, prediction for {t + 1}")

    # the stack: oldest at the back (top), newest in front (bottom)
    span = (args.frames - 1) * args.offset
    size = CARD + span
    fig = plt.figure(figsize=(size, size))
    for k, frame in enumerate(frames):
        back = args.frames - 1 - k
        x = back * args.offset if args.direction == "right" else span - back * args.offset
        y = back * args.offset
        amount = 0.62 * back / max(args.frames - 1, 1)
        card(fig, (x / size, y / size, CARD / size, CARD / size), states[frame], shots[frame], states[frame - 1],
             centre, half, amount)
    save(fig, args.out_dir / "state_window")

    # the prediction for t+1, on its own
    fig = plt.figure(figsize=(CARD, CARD))
    card(fig, (0, 0, 1, 1), predicted, shots[t + 1], states[t], centre, half, 0.0, border=1.2)
    save(fig, args.out_dir / "state_next")


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 300})):
        fig.savefig(out.with_suffix(suffix), transparent=True, pad_inches=0.02, bbox_inches="tight", **extra)
        print(f"wrote {out.with_suffix(suffix)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
