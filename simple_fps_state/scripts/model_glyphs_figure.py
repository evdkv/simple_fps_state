"""Schematic glyphs of the learned parts: the hit model and the motion correction MLP.

python simple_fps_state/scripts/model_glyphs_figure.py [--checkpoint .../final/seed0/best.pt]

Same visual code as rule_glyphs_figure.py: grey = exact rule or fixed feature, blue = learned, solid disc =
state, dashed disc = the rule's prediction. Writes, with transparent backgrounds, to simple_fps_state/figures/:
  hit_geometry    aim and hitbox features of one shot: angle to the victim, miss distance of the ray
  hit_sight       line of sight: occupancy sampled along the shooter-victim segment (clear vs blocked)
  hit_cooldown    a press only fires 5 frames after the last real shot
  hit_pooling     DeepSets: phi per shot, sum, rho, sigmoid -> P(dies)
  hit_glyphs_preview
  mlp_inputs      per-player inputs: last 3 states, prior p-hat, other players nearest first, map features
                  read at p and p-hat, next action
  mlp_map         the trained map grid (first 3 principal components of the learned change as RGB; walls grey)
  mlp_shared      one MLP, shared weights, applied to every player in one batched pass
  mlp_velocity    the rule's velocity runs into a wall; the learned correction removes the part into it
  mlp_glyphs_preview
Each as .pdf, .svg and .png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learned_map_figure as LM  # noqa: E402
from rule_glyphs_figure import (FONT, GHOST, INCH, INK, LEARNED, R_DISC, REPO, RULE, WALL, arrow, disc,  # noqa: E402
                                finish, label, mini_keys, polar, save)

LEARNED_FILL = "#E3EEFA"
BLOCKED = "#C62828"
PLAYER_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def module(ax, xy, w, h, text, size=FONT, fill=LEARNED_FILL, edge=LEARNED):
    """A block: rounded box with a centred label (blue = learned)."""
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0,rounding_size=0.12", facecolor=fill,
                                edgecolor=edge, lw=1.0, zorder=4))
    label(ax, (xy[0] + w / 2, xy[1] + h / 2), text, INK, size=size)


# ---------------------------------------------------------------- hit model
def hit_geometry(ax):
    shooter, victim = (0.0, 0.0), (3.4, 1.0)
    ray_end = (5.0, 0.0)
    ax.plot([shooter[0], ray_end[0]], [shooter[1], ray_end[1]], color=RULE, lw=1.1, zorder=3)
    ax.plot([shooter[0], victim[0]], [shooter[1], victim[1]], color=GHOST, lw=0.8, ls=(0, (1.5, 1.5)), zorder=3)
    ax.plot([victim[0], victim[0]], [victim[1], 0.0], color=INK, lw=1.0, zorder=5)    # closest approach
    ax.add_patch(Circle(victim, 0.55, facecolor="none", edgecolor=RULE, lw=0.8, ls=(0, (2, 1.5)), zorder=4))
    disc(ax, shooter)
    disc(ax, victim)
    angle = np.degrees(np.arctan2(victim[1], victim[0]))
    ax.add_patch(Arc(shooter, 3.0, 3.0, theta1=0, theta2=angle, color=RULE, lw=0.9, zorder=4))
    label(ax, polar(angle / 2, 1.62), "angle", ha="left", size=FONT - 0.5)
    label(ax, (victim[0] + 0.1, 0.22), "miss", INK, ha="left", size=FONT - 0.5)
    label(ax, (victim[0], victim[1] + 0.62), "hitbox", va="bottom", size=FONT - 0.5)
    label(ax, (ray_end[0], -0.12), "view ray", ha="right", va="top", size=FONT - 0.5)
    label(ax, (shooter[0], shooter[1] - 0.45), "shooter", INK, va="top", size=FONT - 0.5)
    return (-0.6, 5.15), (-0.95, 2.1)


def hit_sight(ax):
    shooter = (0.0, 0.0)
    clear, blocked = (4.2, 1.25), (4.2, -1.25)
    wall = (2.15, -1.9, 0.45, 1.35)                                     # x, y, width, height

    def inside(x, y):
        return wall[0] <= x <= wall[0] + wall[2] and wall[1] <= y <= wall[1] + wall[3]

    ax.add_patch(Rectangle(wall[:2], wall[2], wall[3], facecolor=WALL, edgecolor="none", zorder=2))
    for target in (clear, blocked):
        for f in np.linspace(0.12, 0.88, 16):
            x, y = shooter[0] + f * (target[0] - shooter[0]), shooter[1] + f * (target[1] - shooter[1])
            hit = inside(x, y)
            ax.add_patch(Circle((x, y), 0.07, facecolor=BLOCKED if hit else "white",
                                edgecolor=BLOCKED if hit else RULE, lw=0.6, zorder=6))
        disc(ax, target)
    disc(ax, shooter)
    label(ax, (2.0, 0.92), "clear", va="bottom", size=FONT - 0.5)
    label(ax, (1.5, -0.92), "blocked", va="top", ha="right", size=FONT - 0.5)
    label(ax, (2.1, -2.1), "16 samples of the occupancy map", va="top", size=FONT - 0.5)
    return (-0.6, 4.75), (-2.6, 1.75)


def hit_cooldown(ax):
    step, frames = 0.36, 15
    presses, real = (0, 2, 6, 8, 12), (0, 6, 12)
    ax.plot([-0.1, (frames - 1) * step + 0.1], [0, 0], color=RULE, lw=0.8, zorder=2)
    for k in range(frames):
        ax.plot([k * step, k * step], [-0.07, 0.07], color=RULE, lw=0.6, zorder=2)
    for k in real:
        ax.add_patch(Rectangle((k * step, 0.18), 5 * step, 0.42, facecolor="#E6E6E6", edgecolor="none", zorder=1))
    for k in presses:
        fires = k in real
        ax.add_patch(Circle((k * step, 0.39), 0.11, facecolor=INK if fires else "white",
                            edgecolor=INK if fires else RULE, lw=0.8, zorder=5))
    label(ax, (2.5 * step, 0.78), "5-frame cooldown", va="bottom", size=FONT - 0.5)
    label(ax, (0.12, -0.22), "fires", INK, ha="right", va="top", size=FONT - 0.5)
    label(ax, (2 * step - 0.12, -0.22), "ignored", ha="left", va="top", size=FONT - 0.5)
    label(ax, ((frames - 1) * step, -0.22), r"frames $\rightarrow$", ha="right", va="top", size=FONT - 0.5)
    return (-0.55, (frames - 1) * step + 0.3), (-0.65, 1.2)


def hit_pooling(ax):
    ys = (1.3, 0.35, -0.6)
    for k, y in enumerate(ys):
        module(ax, (0.0, y - 0.25), 0.62, 0.5, f"$x_{k + 1}$", fill="white", edge=RULE)
        arrow(ax, (0.66, y), (1.05, y), colour=RULE, lw=0.9, head=6)
        module(ax, (1.08, y - 0.25), 0.62, 0.5, r"$\varphi$")
        arrow(ax, (1.74, y), (2.42, 0.35 + (y - 0.35) * 0.25), colour=LEARNED, lw=0.9, head=6)
    ax.add_patch(Circle((2.7, 0.35), 0.27, facecolor="white", edgecolor=INK, lw=0.9, zorder=4))
    label(ax, (2.7, 0.36), r"$\Sigma$", INK)
    arrow(ax, (2.99, 0.35), (3.4, 0.35), colour=INK, lw=0.9, head=6)
    module(ax, (3.42, 0.1), 0.62, 0.5, r"$\rho$")
    arrow(ax, (3.73, -0.55), (3.73, 0.07), colour=RULE, lw=0.8, head=5)
    label(ax, (3.73, -0.62), r"$\log(1+n)$", va="top", size=FONT - 0.8)
    arrow(ax, (4.08, 0.35), (4.5, 0.35), colour=LEARNED, lw=0.9, head=6)
    label(ax, (4.55, 0.35), r"$\sigma\ \rightarrow\ P(\mathrm{dies})$", INK, ha="left")
    label(ax, (0.31, -1.05), "shots in the\nlast 10 frames", va="top", size=FONT - 0.8)
    return (-0.15, 6.45), (-1.65, 1.7)


# ---------------------------------------------------------------- motion correction MLP
def mlp_inputs(ax):
    focus, prior, cell = (0.0, 0.0), (0.8, 0.55), 0.5
    for (px, py) in (focus, prior):                                     # the 2 x 2 cells bilinear reads
        x0, y0 = np.floor(px / cell - 0.5) * cell, np.floor(py / cell - 0.5) * cell
        ax.add_patch(Rectangle((x0, y0), 2 * cell, 2 * cell, facecolor=LEARNED_FILL, edgecolor="none", zorder=1.5))
        for i in range(3):
            ax.plot([x0 + i * cell] * 2, [y0, y0 + 2 * cell], color=LEARNED, lw=0.4, zorder=1.6)
            ax.plot([x0, x0 + 2 * cell], [y0 + i * cell] * 2, color=LEARNED, lw=0.4, zorder=1.6)
    for xy, shade in (((-1.15, -0.7), "#C9C9C9"), ((-0.6, -0.36), "#9C9C9C")):
        ax.add_patch(Circle(xy, R_DISC * 0.85, facecolor=shade, edgecolor="none", zorder=4))
    disc(ax, focus)
    disc(ax, prior, solid=False)
    label(ax, (prior[0] + 0.6, prior[1] + 0.1), r"$\hat{p}$", ha="left")
    label(ax, (-1.5, -0.75), "last 3\nstates", ha="right", size=FONT - 0.8)
    label(ax, (0.55, 1.75), r"map features at $p$ and $\hat{p}$", LEARNED, va="bottom", size=FONT - 0.5)
    others = [(2.5, -0.9), (-2.1, 1.1), (1.7, -2.2)]
    for rank, xy in enumerate(sorted(others, key=lambda o: np.hypot(*o)), start=1):
        ax.plot([focus[0], xy[0]], [focus[1], xy[1]], color=GHOST, lw=0.7, ls=(0, (1.5, 1.5)), zorder=2)
        ax.add_patch(Circle(xy, R_DISC, facecolor=GHOST, edgecolor=GHOST, zorder=4))
        label(ax, xy, str(rank), "white", size=FONT - 1)
    label(ax, (2.6, -1.45), "other players,\nnearest first", ha="left", va="top", size=FONT - 0.8)
    mini_keys(ax, (-2.6, -2.45), {"W"})
    label(ax, (-1.25, -2.27), "next action", ha="left", size=FONT - 0.8)
    return (-2.75, 4.0), (-2.65, 2.15)


def mlp_map_factory(checkpoint: Path):
    grid, used = LM.load(checkpoint)
    scores, _ = LM.principal_components(grid, used)
    image = LM.rgb_image(scores, used)

    def mlp_map(ax):
        side = 4.2                                                      # the whole 21 m map, drawn 4.2 units wide
        ax.imshow(image, origin="lower", interpolation="nearest", extent=(0, side, 0, side), zorder=1)
        ax.add_patch(Rectangle((0, 0), side, side, facecolor="none", edgecolor=LEARNED, lw=0.9, zorder=3))
        label(ax, (side / 2, -0.15), "16 channels, 0.25 m cells", va="top", size=FONT - 0.5)
        return (-0.1, side + 0.1), (-0.7, side + 0.1)

    return mlp_map


def mlp_shared(ax):
    ys = (1.5, 0.5, -0.5, -1.5)
    module(ax, (1.2, -1.95), 1.45, 3.9, "MLP\n3 × 256\n\nshared\nweights", size=FONT)
    for colour, y in zip(PLAYER_COLOURS, ys):
        ax.add_patch(Circle((0.0, y), R_DISC, facecolor=colour, edgecolor=colour, zorder=5))
        arrow(ax, (R_DISC + 0.05, y), (1.17, y), colour=RULE, lw=0.9, head=6)
        arrow(ax, (2.68, y), (3.2, y), colour=LEARNED, lw=0.9, head=6)
        label(ax, (3.27, y), r"$\Delta v,\ \Delta p,\ \Delta g$", colour, ha="left", size=FONT - 0.3)
    label(ax, (1.92, -2.2), "one batched pass", va="top", size=FONT - 0.5)
    return (-0.5, 5.0), (-2.6, 2.1)


def mlp_velocity(ax):
    wall_x = 3.0
    ax.add_patch(Rectangle((wall_x, -1.9), 0.4, 3.3, facecolor=WALL, edgecolor="none", zorder=2))
    player = (wall_x - R_DISC, -1.3)
    prior_tip = (player[0] + 1.75, player[1] + 1.75)
    final_tip = (player[0], prior_tip[1])
    outline = [pe.withStroke(linewidth=3.2, foreground="white")]
    ax.add_patch(FancyArrowPatch(polar(45, R_DISC, player), prior_tip, arrowstyle="-|>", mutation_scale=8, lw=1.3,
                                 color=RULE, linestyle=(0, (3, 2)), shrinkA=0, shrinkB=0, zorder=4,
                                 path_effects=outline))
    arrow(ax, prior_tip, (final_tip[0] + 0.03, final_tip[1]), colour=LEARNED, lw=1.8, z=6)
    arrow(ax, (player[0], player[1] + R_DISC), final_tip, colour=INK, lw=1.4, z=5)
    disc(ax, player, z=5)
    label(ax, (prior_tip[0] + 0.12, prior_tip[1] - 0.05), r"rule $\hat{v}$", ha="left", va="top", size=FONT - 0.3)
    label(ax, (final_tip[0] - 0.1, final_tip[1] + 0.25), r"learned $\sigma_v\Delta v$", LEARNED, ha="right",
          va="bottom", size=FONT - 0.3)
    label(ax, (final_tip[0] - 0.15, (player[1] + final_tip[1]) / 2), r"$v$", INK, ha="right")
    return (0.4, 5.6), (-1.9, 1.45)


# ---------------------------------------------------------------- output
def render(glyphs, preview_name: str) -> None:
    sizes = []
    for name, _, draw in glyphs:
        probe = plt.figure()
        sizes.append(finish(probe.add_axes((0, 0, 1, 1)), draw(probe.axes[0])))
        plt.close(probe)
        fig = plt.figure(figsize=(sizes[-1][0] * INCH, sizes[-1][1] * INCH))
        ax = fig.add_axes((0, 0, 1, 1))
        finish(ax, draw(ax))
        save(fig, name)
    # preview: glyphs bottom-aligned at one scale, titles on one line above
    gap, title_space = 0.5, 0.9
    width = sum(w for w, _ in sizes) + gap * (len(sizes) - 1)
    total_h = max(h for _, h in sizes) + title_space
    fig = plt.figure(figsize=(width * INCH, total_h * INCH))
    x = 0.0
    for (_, title, draw), (w, h) in zip(glyphs, sizes):
        ax = fig.add_axes((x / width, 0, w / width, h / total_h))
        finish(ax, draw(ax))
        fig.text((x + w / 2) / width, 1 - 0.35 / total_h, title, ha="center", va="center", fontsize=FONT + 0.5)
        x += w + gap
    save(fig, preview_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none"})
    render([("hit_geometry", "Aim and hitbox", hit_geometry), ("hit_sight", "Line of sight", hit_sight),
            ("hit_cooldown", "Weapon cooldown", hit_cooldown), ("hit_pooling", "Pooling over shots", hit_pooling)],
           "hit_glyphs_preview")
    render([("mlp_inputs", "Per-player inputs", mlp_inputs),
            ("mlp_map", "Learned map", mlp_map_factory(args.checkpoint)),
            ("mlp_shared", "Shared over players", mlp_shared),
            ("mlp_velocity", "Velocity correction", mlp_velocity)], "mlp_glyphs_preview")


if __name__ == "__main__":
    main()
