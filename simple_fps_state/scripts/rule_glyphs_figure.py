"""Schematic glyphs of the model's rules, for the design figure.

python simple_fps_state/scripts/rule_glyphs_figure.py

One visual code throughout: grey = exact rule (no parameters), blue = learned, solid disc = state,
dashed disc = the rule's prediction. Writes, with transparent backgrounds, to simple_fps_state/figures/:
  rule_view       top-down: the view turns by the look action (exact)
  rule_move       top-down: pressed keys give 6 m/s along the view, landing at the predicted position
  rule_jump       side view: a jump launches at 6.5 m/s and gravity (18 m/s^2) bends it into a parabola
  rule_timer      a dead player waits 30 frames, then respawns at one of 8 points, chosen uniformly
  rule_residual   top-down: the prior runs into a wall and the learned residual corrects it
  rule_glyphs_preview   all five side by side with titles
Each as .pdf, .svg and .png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "simple_fps_state" / "figures"
RULE, GHOST, LEARNED, INK, WALL = "#6B6B6B", "#8A8A8A", "#2B67B0", "#1E1E1E", "#4A4A4A"
R_DISC = 0.33          # player disc radius in glyph units
INCH = 0.3             # inches per glyph unit
FONT = 7.0


# ---------------------------------------------------------------- primitives
def disc(ax, xy, solid: bool = True, colour: str = INK, z: int = 5) -> None:
    if solid:
        ax.add_patch(Circle(xy, R_DISC, facecolor=colour, edgecolor=colour, lw=1.0, zorder=z))
    else:
        ax.add_patch(Circle(xy, R_DISC, facecolor="white", edgecolor=GHOST, lw=1.0, ls=(0, (2.2, 1.6)), zorder=z))


def arrow(ax, start, end, colour: str = RULE, lw: float = 1.3, dashed: bool = False, rad: float = 0.0,
          z: int = 4, head: float = 8) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=head, lw=lw, color=colour,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
                                 linestyle=(0, (3, 2)) if dashed else "-"))


def label(ax, xy, text: str, colour: str = RULE, ha: str = "center", va: str = "center", size: float = FONT) -> None:
    ax.text(*xy, text, color=colour, ha=ha, va=va, fontsize=size, zorder=8)


def polar(angle_deg: float, length: float, origin=(0.0, 0.0)) -> tuple[float, float]:
    a = np.radians(angle_deg)
    return origin[0] + length * np.cos(a), origin[1] + length * np.sin(a)


def view_arrow(ax, centre, angle_deg: float, length: float, colour: str = INK, lw: float = 1.2) -> None:
    arrow(ax, polar(angle_deg, R_DISC, centre), polar(angle_deg, length, centre), colour=colour, lw=lw, head=7)


def mini_keys(ax, origin, pressed: set[str], size: float = 0.36, gap: float = 0.06) -> None:
    for letter, col, row in (("W", 1, 1), ("A", 0, 0), ("S", 1, 0), ("D", 2, 0)):
        x, y = origin[0] + col * (size + gap), origin[1] + row * (size + gap)
        down = letter in pressed
        ax.add_patch(FancyBboxPatch((x, y), size, size, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=INK if down else "white", edgecolor=INK if down else GHOST,
                                    lw=0.7, zorder=6))
        label(ax, (x + size / 2, y + size / 2), letter, "white" if down else INK, size=4.6)


# ---------------------------------------------------------------- glyphs (each returns its limits)
def glyph_view(ax):
    centre = (0.0, 0.0)
    disc(ax, centre)
    view_arrow(ax, centre, 105, 1.55, colour=GHOST, lw=1.0)            # old view
    view_arrow(ax, centre, 50, 1.55)                                    # new view
    arrow(ax, polar(101, 1.15), polar(56, 1.15), colour=RULE, lw=0.9, rad=-0.32, head=6)
    label(ax, polar(78, 1.62), r"$+\Delta\psi$")
    label(ax, polar(105, 1.85), r"$\psi$", GHOST)
    label(ax, polar(50, 1.85), r"$\psi'$", INK)
    return (-1.2, 1.7), (-0.7, 2.25)


def glyph_move(ax):
    centre = (0.0, 0.0)
    view, move = 80, 80 - 45                                            # W + D: 45 degrees right of the view
    disc(ax, centre)
    view_arrow(ax, centre, view, 1.2, lw=1.0)
    ghost = polar(move, 2.35)
    arrow(ax, polar(move, R_DISC), polar(move, 2.35 - R_DISC), colour=RULE, lw=1.4)
    disc(ax, ghost, solid=False)
    label(ax, polar(move - 14, 1.35), "6 m/s", ha="left", va="top")
    label(ax, (ghost[0] + 0.45, ghost[1]), r"$\hat{p}$", ha="left")
    mini_keys(ax, (-1.0, -1.35), {"W", "D"})
    return (-1.15, 3.0), (-1.45, 1.75)


def glyph_jump(ax):
    floor = 0.0
    ax.plot([-0.7, 4.7], [floor, floor], color=INK, lw=1.0, zorder=3)
    for x in np.arange(-0.6, 4.7, 0.3):                                 # hatching under the floor
        ax.plot([x, x - 0.18], [floor, floor - 0.18], color=GHOST, lw=0.5, zorder=2)
    height, span = 1.35, 4.0
    xs = np.linspace(0, span, 60)
    ys = floor + R_DISC + height * (1 - ((xs - span / 2) / (span / 2)) ** 2)
    ax.plot(xs, ys, color=GHOST, lw=0.8, ls=(0, (1.5, 1.5)), zorder=3)
    for x in (1.0, 2.0, 3.0, 4.0):
        disc(ax, (x, floor + R_DISC + height * (1 - ((x - span / 2) / (span / 2)) ** 2)), solid=False)
    disc(ax, (0.0, floor + R_DISC))
    arrow(ax, (-0.05, floor + 2 * R_DISC + 0.05), (-0.05, floor + 2 * R_DISC + 1.05), colour=RULE, lw=1.4)
    label(ax, (-0.25, floor + 2 * R_DISC + 0.6), "jump", ha="right")
    arrow(ax, (2.0, floor + R_DISC + height + 0.95), (2.0, floor + R_DISC + height + 0.42), colour=RULE, lw=1.4)
    label(ax, (2.2, floor + R_DISC + height + 0.72), r"$g$", ha="left")
    return (-1.15, 4.75), (-0.3, 2.75)


def glyph_timer(ax):
    segments, filled, width, height, y = 30, 18, 3.0, 0.38, 0.15
    step = width / segments
    for k in range(segments):
        ax.add_patch(Rectangle((k * step, y), step, height, facecolor=RULE if k < filled else "white",
                               edgecolor=GHOST, lw=0.35, zorder=3))
    ax.scatter([-0.42], [y + height / 2], marker="x", s=30, color=INK, linewidth=1.5, zorder=5)
    label(ax, (width / 2, y + height + 0.22), "dead for 30 frames", va="bottom")
    arrow(ax, (width + 0.12, y + height / 2), (width + 0.75, y + height / 2), colour=RULE, lw=1.3)
    # mini map with the 8 spawn points; the player appears at one of them
    side, x0, y0 = 2.5, width + 0.85, y + height / 2 - 1.25
    scale = side / (2 * 10.0)
    centre = (x0 + side / 2, y0 + side / 2)
    ax.add_patch(Rectangle((x0, y0), side, side, facecolor="white", edgecolor=WALL, lw=1.6, zorder=3))
    half, tip, stub = 0.13 * scale, 3.5 * scale, 6.5 * scale
    for (a, b) in ((-tip, tip), (stub, 10 * scale), (-10 * scale, -stub)):
        ax.add_patch(Rectangle((centre[0] + a, centre[1] - half), b - a, 2 * half, color=WALL, lw=0, zorder=3))
        ax.add_patch(Rectangle((centre[0] - half, centre[1] + a), 2 * half, b - a, color=WALL, lw=0, zorder=3))
    spawns = [(-7, -5), (-7, 5), (-5, -7), (-5, 7), (5, -7), (5, 7), (7, -5), (7, 5)]
    for k, (sx, sz) in enumerate(spawns):
        px, pz = centre[0] + sx * scale, centre[1] + sz * scale
        if k == 5:
            ax.add_patch(Circle((px, pz), 0.17, facecolor=INK, edgecolor=INK, zorder=6))
        else:
            ax.scatter([px], [pz], marker="D", s=10, facecolor="white", edgecolor=RULE, linewidth=0.7, zorder=5)
    label(ax, (centre[0], y0 - 0.2), "1 of 8, uniform", va="top")
    return (-0.75, x0 + side + 0.1), (y0 - 0.65, y0 + side + 0.12)


def glyph_residual(ax):
    wall_x, wall_w = 2.65, 0.4
    ax.add_patch(Rectangle((wall_x, -1.5), wall_w, 3.3, facecolor=WALL, edgecolor="none", zorder=2))
    start, ghost = (0.0, -0.95), (wall_x + 0.75, 0.75)
    final = (wall_x - R_DISC, ghost[1])
    disc(ax, start)
    direction = np.subtract(ghost, start) / np.linalg.norm(np.subtract(ghost, start))
    arrow(ax, tuple(np.add(start, R_DISC * direction)), tuple(np.subtract(ghost, R_DISC * direction)),
          colour=RULE, lw=1.3, dashed=True, z=3)
    disc(ax, ghost, solid=False, z=6)
    arrow(ax, (ghost[0] - 0.05, ghost[1] + 0.02), (final[0] + R_DISC + 0.02, final[1] + 0.02), colour=LEARNED,
          lw=1.8, z=7, head=8)
    disc(ax, final, z=6)
    label(ax, (ghost[0] + R_DISC + 0.12, ghost[1]), r"rule $\hat{p}$", ha="left")
    label(ax, (final[0] - R_DISC - 0.08, final[1] + R_DISC + 0.05), r"learned $\sigma\Delta p$", LEARNED,
          ha="right", va="bottom")
    label(ax, (0.55, -0.95), r"$p = \hat{p} + \sigma\Delta p$", INK, ha="left", size=FONT - 0.5)
    return (-0.6, 4.85), (-1.5, 1.8)


GLYPHS = [("view", "View", glyph_view), ("move", "Move", glyph_move), ("jump", "Jump and gravity", glyph_jump),
          ("timer", "Death timer and respawn", glyph_timer), ("residual", "Rule + learned residual", glyph_residual)]


# ---------------------------------------------------------------- output
def finish(ax, limits) -> tuple[float, float]:
    (x0, x1), (y0, y1) = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    return x1 - x0, y1 - y0


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 300})):
        fig.savefig((OUT / name).with_suffix(suffix), transparent=True, bbox_inches="tight", pad_inches=0.02, **extra)
    print(f"wrote {OUT / name}.{{pdf,svg,png}}")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none"})
    sizes = []
    for name, _, draw in GLYPHS:                                        # one file per glyph
        probe = plt.figure()
        width, height = finish(probe.add_axes((0, 0, 1, 1)), draw(probe.axes[0]))
        plt.close(probe)
        sizes.append((width, height))
        fig = plt.figure(figsize=(width * INCH, height * INCH))
        ax = fig.add_axes((0, 0, 1, 1))
        finish(ax, draw(ax))
        save(fig, f"rule_{name}")
    # preview: all glyphs side by side at the same scale
    tallest = max(h for _, h in sizes)
    fig = plt.figure(figsize=(sum(w for w, _ in sizes) * INCH * 1.08, tallest * INCH + 0.35))
    grid = fig.add_gridspec(1, len(GLYPHS), width_ratios=[w for w, _ in sizes], wspace=0.12)
    for k, (_, title, draw) in enumerate(GLYPHS):
        ax = fig.add_subplot(grid[0, k])
        width, height = finish(ax, draw(ax))
        ax.set_anchor("S")
        ax.set_title(title, fontsize=FONT + 0.5, pad=4)
    save(fig, "rule_glyphs_preview")


if __name__ == "__main__":
    main()
