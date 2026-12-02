"""Paper figure of the simple-FPS state machine (final model, configs/default.yaml).

python simple_fps_state/scripts/architecture_figure.py [--checkpoint checkpoints/simple_fps_v2/best.pt]

Writes simple_fps_state/figures/architecture.{pdf,svg,png}. The two small map insets are real: the
occupancy grid used for line of sight and the first principal component of the learned motion map,
both read from the checkpoint (any trained checkpoint works; the map tensors are the same shape).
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from simple_fps_state import rules as R  # noqa: E402

# colour roles: exact rules (no parameters), learned, fixed but measured from the training data
RULE = ("#F1F1F1", "#6B6B6B")
LEARNED = ("#E3EEFA", "#2B67B0")
DATA = ("#FCEBD6", "#C0731A")
INK = "#1E1E1E"
MUTED = "#555555"
EXTENT = 10.5


# ---------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, colours, lw=0.9, radius=0.9, z=1):
    face, edge = colours
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))


def title(ax, x, y, text, tag=None, colours=None, size=7.6):
    ax.text(x, y, text, fontsize=size, fontweight="bold", color=INK, va="top", ha="left", zorder=5)
    if tag:
        ax.text(x, y - 2.3, tag, fontsize=5.9, color=colours[1], va="top", ha="left", style="italic", zorder=5)


def lines(ax, x, y, items, size=6.0, step=2.2, color=INK, bullet=True):
    for k, item in enumerate(items):
        continued = item.startswith("  ")
        prefix = "   " if (bullet and continued) else ("• " if bullet else "")
        ax.text(x, y - k * step, prefix + item.strip() if bullet else item, fontsize=size, color=color,
                va="top", ha="left", zorder=5)


def arrow(ax, start, end, label=None, label_xy=None, rad=0.0, color=INK, lw=0.9, ha="center", style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=7, linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))
    if label:
        lx, ly = label_xy if label_xy else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.9)
        ax.text(lx, ly, label, fontsize=5.9, color=MUTED, ha=ha, va="bottom", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9))


def chip(ax, x, y, w, h, text, colours, size=6.2):
    box(ax, x, y, w, h, colours, lw=0.7, radius=0.6, z=3)
    ax.text(x + w / 2, y + h / 2, text, fontsize=size, ha="center", va="center", color=INK, zorder=5)


def inset_image(ax, image, x, y, size, cmap, colours, vmin=None, vmax=None):
    ax.imshow(image, extent=(x, x + size, y, y + size), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="nearest", zorder=3)
    ax.add_patch(Rectangle((x, y), size, size, fill=False, edgecolor=colours[1], linewidth=0.6, zorder=4))


# ---------------------------------------------------------------- map insets
def load_maps(checkpoint: Path | None):
    if checkpoint is None or not checkpoint.exists():
        return None, None
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    occupancy = weights["hit.occupancy"][0, 0].numpy()
    grid = weights["motion_map.grid"][0].flatten(1).T.numpy()                  # [cells, channels]
    grid = grid - grid.mean(0)
    _, _, vt = np.linalg.svd(grid, full_matrices=False)
    cells = weights["motion_map.grid"].shape[-1]
    learned = (grid @ vt[0]).reshape(cells, cells)
    # grid_sample(align_corners=True) puts row 0 at z = -extent, column 0 at x = -extent
    # hide cells nobody ever stood in (the map is untrained there)
    centres = np.linspace(-EXTENT, EXTENT, cells)
    index = np.clip(((centres + EXTENT) / (2 * EXTENT) * occupancy.shape[0]).astype(int), 0, occupancy.shape[0] - 1)
    learned = np.ma.masked_where(occupancy[np.ix_(index, index)] < 0.5, learned)
    return occupancy, learned


def hit_glyph(ax, x, y, size, occupancy):
    """Top-down sketch of one shot: shooter, aim ray, victim hitbox, line-of-sight samples."""
    if occupancy is not None:
        inset_image(ax, occupancy, x, y, size, "Greys_r", DATA, vmin=-0.6, vmax=1.15)
    to = lambda wx, wz: (x + (wx + EXTENT) / (2 * EXTENT) * size, y + (wz + EXTENT) / (2 * EXTENT) * size)
    shooter, victim = np.array([-6.0, -2.0]), np.array([1.5, 3.2])
    aim = victim + np.array([0.9, -0.9]) - shooter
    aim = aim / np.linalg.norm(aim)
    ray_end = shooter + aim * 11.5
    ax.plot(*zip(to(*shooter), to(*ray_end)), color="#C62828", lw=0.8, zorder=6)
    for f in np.linspace(0.05, 0.95, 8):
        px, pz = shooter + f * (victim - shooter)
        ax.add_patch(Circle(to(px, pz), 0.23, facecolor=DATA[1], edgecolor="none", zorder=6))
    ax.add_patch(Circle(to(*shooter), 0.55, facecolor=INK, edgecolor="white", lw=0.4, zorder=7))
    ax.add_patch(Circle(to(*victim), 0.35 / (2 * EXTENT) * size * 4, facecolor="none", edgecolor=INK,
                        lw=0.6, ls=(0, (1.5, 1)), zorder=7))
    ax.add_patch(Circle(to(*victim), 0.55, facecolor="#C62828", edgecolor="white", lw=0.4, zorder=7))
    closest = shooter + aim * np.dot(victim - shooter, aim)
    ax.plot(*zip(to(*victim), to(*closest)), color=INK, lw=0.6, zorder=7)
    ax.text(*to(-6.0, -4.6), "$i$", fontsize=5.8, ha="center", va="center", zorder=8, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.8))
    ax.text(*to(3.8, 5.6), "$j$", fontsize=5.8, ha="center", va="center", zorder=8, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.8))


# ---------------------------------------------------------------- figure
def draw(occupancy, learned_map) -> plt.Figure:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    x0, x1, y0, y1 = 0.0, 100.0, -1.5, 70.0
    fig = plt.figure(figsize=(7.16, 7.16 * (y1 - y0) / (x1 - x0)))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    top, mid_top, mid_bottom, bottom = 66.0, 40.0, 37.0, 9.0      # two rows of modules
    flow_y = 23.0                                                # main left-to-right flow in the bottom row

    # ---------------- inputs
    box(ax, 1, mid_top, 16, top - mid_top, ("white", INK), lw=0.8)
    title(ax, 2.1, top - 1.1, "State window")
    ax.text(2.1, top - 4.0, r"$s_{t-39:t}$  [40 × 4 × 13]", fontsize=6.2, va="top", color=INK)
    lines(ax, 2.1, top - 7.2, ["position $p$", "velocity $v$", r"yaw $\psi$, pitch $\theta$", "dead, grounded"])
    for k in range(5):                                   # stacked-frame glyph
        ax.add_patch(Rectangle((8.2 + 0.75 * k, 41.4 + 0.75 * k), 4.6, 3.0, facecolor="white",
                               edgecolor=MUTED, lw=0.5, zorder=3))
    ax.text(7.6, 43.0, "40\nframes", fontsize=5.0, ha="right", va="center", color=MUTED, linespacing=1.0)

    box(ax, 1, bottom, 16, mid_bottom - bottom, ("white", INK), lw=0.8)
    title(ax, 2.1, mid_bottom - 1.1, "Actions")
    ax.text(2.1, mid_bottom - 4.0, r"$a_{t-39:t+1}$  [41 × 4 × 8]", fontsize=6.2, va="top", color=INK)
    lines(ax, 2.1, mid_bottom - 7.2, ["keys: forward, back,", "  right, left, fire, jump",
                                      r"look: $\Delta\psi$, $\Delta\theta$"])
    ax.text(2.1, bottom + 3.2, r"$a_{t+1}$ moves $s_t \rightarrow s_{t+1}$", fontsize=5.6, va="top", color=MUTED)

    # input bus: left vertical, then along the top into both upper modules
    bus_x, bus_top = 18.6, 68.2
    ax.plot([bus_x, bus_x], [flow_y, bus_top], color=INK, lw=0.9, zorder=2)
    ax.plot([bus_x, 74.0], [bus_top, bus_top], color=INK, lw=0.9, zorder=2)
    for yy in ((top + mid_top) / 2, flow_y):
        ax.plot([17, bus_x], [yy, yy], color=INK, lw=0.9, zorder=2)
    arrow(ax, (33.0, bus_top), (33.0, top))
    arrow(ax, (74.0, bus_top), (74.0, top))
    arrow(ax, (bus_x, flow_y), (21, flow_y))

    # ---------------- death timer and respawn (rules), top left
    box(ax, 21, mid_top, 24.5, top - mid_top, RULE)
    title(ax, 22.2, top - 1.1, "Death timer and respawn", "exact rules, no parameters", RULE)
    lines(ax, 22.4, top - 6.6, ["dead for exactly 30 frames,", "  state frozen",
                                "then respawn at 1 of 8 points,", "  chosen uniformly",
                                "the spawn state replaces", "  the motion history"])
    spawn_x, spawn_y, spawn_s = 38.4, 41.3, 5.6
    ax.add_patch(Rectangle((spawn_x, spawn_y), spawn_s, spawn_s, facecolor="white", edgecolor=RULE[1], lw=0.5,
                           zorder=4))
    for sx, sz in R.SPAWN_POINTS_XZ:
        ax.add_patch(Circle((spawn_x + (sx + EXTENT) / (2 * EXTENT) * spawn_s,
                             spawn_y + (sz + EXTENT) / (2 * EXTENT) * spawn_s), 0.3,
                            facecolor=RULE[1], edgecolor="none", zorder=5))
    ax.text(spawn_x - 0.6, spawn_y + spawn_s / 2, "spawn\npoints", fontsize=5.0, ha="right", va="center",
            color=MUTED, linespacing=1.0)

    # ---------------- hit model (learned) with occupancy (data), top right
    box(ax, 49, mid_top, 50, top - mid_top, LEARNED)
    title(ax, 50.2, top - 1.1, r"Hit model: $P(\mathrm{dies}_{t+1})$ for each victim $j$",
          "learned, 14k parameters", LEARNED)
    ax.text(50.2, top - 6.6, r"features $\phi_{ik}$ of each shot by player $i$ in the last 10 frames:",
            fontsize=6.1, va="top", color=INK)
    lines(ax, 50.6, top - 9.0, ["aim: angle, distance, $j$ in $i$'s view",
                                "hitbox: ray miss distance, ray height",
                                "line of sight: 16 occupancy samples",
                                "cooldown: real shot (5-frame rule),",
                                "  frames since the previous press",
                                "shot age"], step=2.15)
    hit_glyph(ax, 84.6, 48.6, 13.0, occupancy)
    ax.text(91.1, 48.1, "occupancy grid, one shot", fontsize=5.0, ha="center", va="top", color=DATA[1])
    cy, ch = 40.9, 2.8
    chip(ax, 50.4, cy, 9.6, ch, r"$\psi$: MLP 2×64", LEARNED)
    chip(ax, 62.6, cy, 12.8, ch, r"$\Sigma$ over valid shots", ("white", LEARNED[1]))
    chip(ax, 77.6, cy, 20.2, ch, r"$\rho$(sum, log(1+n)) → sigmoid", LEARNED)
    for a, b in ((60.0, 62.6), (75.4, 77.6)):
        arrow(ax, (a, cy + ch / 2), (b, cy + ch / 2))

    # ---------------- physics prior (rules), bottom left
    box(ax, 21, bottom, 24.5, mid_bottom - bottom, RULE)
    title(ax, 22.2, mid_bottom - 1.1, "Physics prior", "exact rules, no parameters", RULE)
    lines(ax, 22.4, mid_bottom - 6.6, [r"$\hat\psi = \mathrm{wrap}(\psi + \Delta\psi)$",
                                       r"$\hat\theta = \mathrm{clip}(\theta + \Delta\theta)$",
                                       r"$\hat v_{xz}$ = 6 m/s × keys, rotated",
                                       r"$\hat v_y$: gravity $-18$ m/s²; jump 6.5",
                                       r"$\hat p = p + \frac{1}{2}(v + \hat v)\,\Delta t$",
                                       "grounded: jump and landing rule"], step=2.45)
    ax.text(33.25, bottom + 0.8, "view is exact; motion is wrong at\nwalls and some bot decision ticks",
            fontsize=5.0, ha="center", va="bottom", color=MUTED, linespacing=1.05)

    # ---------------- motion residual MLP (learned), bottom middle
    box(ax, 49, bottom, 34.5, mid_bottom - bottom, LEARNED)
    title(ax, 50.2, mid_bottom - 1.1, "Motion residual MLP", "learned, 282k parameters (116k in the map)", LEARNED)
    ax.text(50.2, mid_bottom - 6.6, "inputs for each player:", fontsize=6.1, va="top", color=INK)
    lines(ax, 50.6, mid_bottom - 9.0, ["last 3 states; last 3 + next action",
                                       r"prior $\hat v$, $\hat p - p$, $\hat\psi$",
                                       r"learned map $M$ at $p$ and $\hat p$",
                                       "  (16 channels, 0.25 m cells)",
                                       "other players, nearest first:",
                                       "  relative position, velocity, dead",
                                       "flags: dies, respawning"], step=2.1)
    if learned_map is not None:
        limit = float(np.percentile(np.abs(learned_map.compressed()), 98))
        inset_image(ax, learned_map, 74.2, 22.6, 8.2, "RdBu_r", LEARNED, vmin=-limit, vmax=limit)
        ax.text(78.3, 22.1, r"$M$, 1st PC", fontsize=5.0, ha="center", va="top", color=LEARNED[1])
    chip(ax, 50.4, bottom + 0.9, 10.4, 2.8, "MLP 3×256", LEARNED)
    arrow(ax, (60.8, bottom + 2.3), (62.8, bottom + 2.3))
    ax.text(63.2, bottom + 2.3, r"$\Delta v,\ \Delta p,\ \Delta g$", fontsize=6.1, va="center", color=INK)
    ax.text(73.4, bottom + 4.4, r"$v = \hat v + \sigma_v \Delta v$" + "\n" + r"$p = \hat p + \sigma_p \Delta p$",
            fontsize=5.9, va="center", ha="left", color=INK, linespacing=1.3)

    # ---------------- next state, bottom right
    box(ax, 86.5, bottom, 12.5, mid_bottom - bottom, ("white", INK), lw=1.0)
    title(ax, 87.5, mid_bottom - 1.1, "Next state")
    ax.text(87.5, mid_bottom - 4.0, r"$s_{t+1}$ [4 × 13]", fontsize=6.2, va="top", color=INK)
    lines(ax, 87.5, mid_bottom - 7.4, ["staying dead:", "  copy of $s_t$", "dies:", "  dead = 1, $v$ = 0",
                                       "otherwise:", "  $p$, $v$, grounded", "  from the MLP,",
                                       r"  view $\hat\psi, \hat\theta$"], size=5.8, step=2.05, bullet=False)

    # ---------------- arrows between modules
    arrow(ax, (45.5, flow_y), (49.0, flow_y))                                   # prior -> motion
    arrow(ax, (83.5, flow_y), (86.5, flow_y))                                   # motion -> next
    for x, label in ((33.0, "respawn"), (56.0, "dies"), (92.75, "dies")):        # top row -> bottom row
        arrow(ax, (x, mid_top), (x, mid_bottom))
        ax.text(x + 0.7, (mid_top + mid_bottom) / 2, label, fontsize=5.7, color=MUTED, va="center", ha="left")

    # rollout loop
    loop_y = 4.6
    ax.plot([92.75, 92.75], [bottom, loop_y], color=INK, lw=0.9, zorder=2)
    ax.plot([92.75, 9.0], [loop_y, loop_y], color=INK, lw=0.9, zorder=2)
    arrow(ax, (9.0, loop_y), (9.0, bottom))
    ax.text(51.0, loop_y + 0.5, r"rollout: append $s_{t+1}$ to the window, drop the oldest frame, "
            r"repeat with the next action", fontsize=6.0, ha="center", va="bottom", color=INK)

    # legend
    items = [(RULE, "exact rule, no parameters"), (LEARNED, "learned"), (DATA, "fixed, measured from training data")]
    for lx, (colours, label) in zip((24.0, 47.0, 60.0), items):
        box(ax, lx, -0.6, 2.4, 1.6, colours, lw=0.7, radius=0.3)
        ax.text(lx + 3.1, 0.2, label, fontsize=5.8, va="center", color=INK)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=REPO / "checkpoints" / "simple_fps_v2" / "best.pt")
    parser.add_argument("--out", type=Path, default=REPO / "simple_fps_state" / "figures" / "architecture")
    args = parser.parse_args()
    occupancy, learned_map = load_maps(args.checkpoint)
    fig = draw(occupancy, learned_map)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(suffix), bbox_inches="tight", pad_inches=0.02, **extra)
        print(f"wrote {args.out.with_suffix(suffix)}")


if __name__ == "__main__":
    main()
