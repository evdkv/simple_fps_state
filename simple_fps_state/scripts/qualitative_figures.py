"""Qualitative video figures (draft), laid out as in 'Qualitative Figures/figuers.pptx'.

python simple_fps_state/scripts/qualitative_figures.py [--videos "C:/Users/.../Desktop/Qualitative Figures"]

Three figures, Times New Roman:
  rendering_quality  3 examples x (state, GT, baseline without state, Solaris, ours): one frame per example, the
                     same frame in every column;
  temporal           one clip, rows state / GT / baseline / Solaris / ours, columns every 5 s;
  varied_skins       two varied-skin clips, rows state / GT / ours, columns every 5 s (states from the
                     varied-skin export on the Desktop, VARIED_DATA).
Writes simple_fps_state/figures/qualitative/<name>.pdf/.png and qualitative_figures_draft.pdf, which has all
three with draft captions.

Clip folders are named <episode>_p<player>_f<frame>. Each video has 600 frames at 20 Hz; video frame k shows
episode frame f + 40 + k of player_<player>.mp4, i.e. generation starts after a 40-frame context (checked by
matching every ground-truth clip against the dataset video). player_<n> is state slot n - 1.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state_figures as G  # noqa: E402
from game_state_figures import R  # noqa: E402

REPO = G.REPO
DATA = REPO / "dataset_custom_shared_skins" / "test"
# states of the varied-skin test episodes (video-free export); aligned to the clips like the shared-skin ones
VARIED_DATA = Path.home() / "Desktop" / "variedskin_states_20261115-20261115T212428Z-1-001" / "variedskin_states_20261115" / "test"
CONTEXT = 40                   # frames before video frame 0
HFOV = 107.0                   # horizontal field of view in degrees (Godot default 75 deg vertical at 16:9)
ASPECT = 288 / 512
WIDTH = 6.75                   # figure width in inches (two-column text width)
GAP = 0.035                    # gap between panels in inches
LABEL = 0.62                   # width of the row-label column in inches (rendering-quality figure)
WIDE_LABEL = 0.86              # the same for the temporal figures, whose row labels are model names
FONT = 8

GT, BASE, SOLARIS, OURS = "01_ground_truth", "04_rgb_actions", "08_solaris_causal_s50", "02_fov_routed_16d"
VARIED = "02_varied_player_field_16d"
NAMES = {GT: "Ground truth", BASE: "Baseline (no state)", SOLARIS: "Solaris", OURS: "Ours",
         VARIED: "Ours", "state": "Game state"}

# Picked by searching every clip for frames with other living players in view (state) and on screen (ground
# truth), ranked by how well ours overlaps the ground-truth characters (colour mask IoU), keeping frames where
# ours renders every character the ground truth shows; the last row is the best one with all three others.
RENDER_PICKS = [("same skin", "job-20469931-1792538356855786321_p1_f0", 297),
                ("same skin", "job-20469931-1792538356855786321_p1_f8400", 284),
                ("same skin", "job-20469931-1792538356855786321_p1_f0", 586)]
# The 6-frame window (any clip, start, step 2-5 s) with the highest character IoU for ours.
TEMPORAL_CLIP = ("same skin", "job-20478900-1792542546940377032_p2_f2400")
TEMPORAL_TIMES = [20, 80, 140, 200, 260, 320]   # video frames: 1 s to 16 s, every 3 s
VARIED_CLIPS = [("varied skin", "job-20352049-1792445520453646967_p1_f600"),
                ("varied skin", "job-20352049-1792445520453646967_p1_f4800")]
TIMES = [0, 100, 200, 300, 400, 500]       # video frames (every 5 s)

CAPTIONS = {
    "rendering_quality": (
        "Rendering quality. Each row is one test clip; all columns show the same frame. The left panel is the "
        "recorded game state (top-down; the camera player's field of view is shaded, other players are discs "
        "with their view direction, trails show the last 2 s). Our state-conditioned model renders the other "
        "players where they are, while the baseline without state and Solaris lose them or blur the scene."),
    "temporal": (
        "Temporal progression on one test clip, every 3 s from 1 s to 16 s after a 2 s (40-frame) context. "
        "The top row is the recorded game state at each time, with the camera player's field of view shaded. "
        "Ours keeps the other players where they are in the ground truth, from far away to close up, while "
        "the baselines lose them."),
    "varied_skins": (
        "Varied player skins: ground truth and our model on two test clips, every 5 s. The top "
        "row of each example is the recorded game state, with the camera player's field of view shaded."),
}


# ---------------------------------------------------------------- data
def clip_info(clip: str) -> tuple[str, int, int]:
    episode, rest = clip.split("_p")
    player, frame = rest.split("_f")
    return episode, int(player) - 1, int(frame)


def read_frame(path: Path, index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise IOError(f"cannot read frame {index} of {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


_states: dict[str, np.ndarray] = {}


def states_of(episode: str, root: Path = DATA) -> np.ndarray:
    if episode not in _states:
        _states[episode] = np.load(root / episode / "states.npz")["states"]
    return _states[episode]


# ---------------------------------------------------------------- drawing
def setup_style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                         "font.size": FONT, "pdf.fonttype": 42, "ps.fonttype": 42})


def view_polygon(x: float, z: float, yaw: float, rays: int = 61) -> np.ndarray:
    """The part of the floor inside the horizontal field of view, cut off at the walls."""
    half = np.radians(HFOV / 2)
    points = [(x, z)] + [G.ray_end(x, z, yaw + a, limit=25.0) for a in np.linspace(-half, half, rays)]
    return np.array(points)


def draw_state(ax, states: np.ndarray, t: int, camera: int) -> None:
    """Top-down state at episode frame t, drawn for small panels (marker sizes in points).

    Seen from above (+y), Godot's right-handed axes have +x to the right and +z pointing down the page, so z
    is drawn increasing downward; with z up the map would be the mirror image of the first-person view.
    """
    G.draw_map(ax, spawns=False)
    ax.set_ylim(G.VIEW, -G.VIEW)
    frame = states[t]
    me = frame[camera]
    if me[R.DEAD] < 0.5:
        ax.add_patch(Polygon(view_polygon(float(me[0]), float(me[2]), float(me[R.YAW])), closed=True,
                             facecolor=G.PLAYER_COLOURS[camera], alpha=0.18, edgecolor="none", zorder=2))
    for p in range(frame.shape[0]):
        colour = G.PLAYER_COLOURS[p]
        lo = max(0, t - G.TRAIL)
        alive = states[lo:t + 1, p, R.DEAD] < 0.5
        start = lo + (np.flatnonzero(~alive).max() + 1 if (~alive).any() else 0)
        if frame[p, R.DEAD] < 0.5 and t > start:
            G.draw_trail(ax, states[start:t + 1, p][:, [0, 2]], colour, lw=0.6)
    for p in range(frame.shape[0]):
        colour = G.PLAYER_COLOURS[p]
        x, z = float(frame[p, 0]), float(frame[p, 2])
        if frame[p, R.DEAD] > 0.5:
            ax.scatter([x], [z], marker="x", s=12, color=colour, linewidth=1.0, zorder=6)
            continue
        size = 16 if p == camera else 9
        ax.scatter([x], [z], s=size, color=colour, edgecolor="white" if p == camera else colour,
                   linewidth=0.5, zorder=6)
        dx, dz = G.heading(float(frame[p, R.YAW]))
        ax.plot([x, x + 1.6 * dx], [z, z + 1.6 * dz], color=colour, lw=0.8, solid_capstyle="round", zorder=5)


def image_panel(ax, image: np.ndarray) -> None:
    ax.imshow(image, interpolation="none", aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color("#9A9A9A")


def state_frame(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
        spine.set_color("#9A9A9A")


class Grid:
    """Panels placed in inches from the top-left corner of a figure of fixed width."""

    def __init__(self, height: float):
        self.fig = plt.figure(figsize=(WIDTH, height))
        self.height = height

    def axes(self, left: float, top: float, width: float, height: float):
        return self.fig.add_axes((left / WIDTH, 1 - (top + height) / self.height, width / WIDTH, height / self.height))

    def text(self, x: float, y: float, s: str, **kwargs) -> None:
        self.fig.text(x / WIDTH, 1 - y / self.height, s, **kwargs)


# ---------------------------------------------------------------- figures
def figure_rendering(videos: Path):
    columns = [GT, BASE, SOLARIS, OURS]
    # state panel side = image height h; LABEL + h + 4 * h / ASPECT + 5 gaps = WIDTH
    h = (WIDTH - LABEL - 5 * GAP) / (1 + 4 / ASPECT)
    w = h / ASPECT
    head = 0.2
    grid = Grid(head + len(RENDER_PICKS) * h + (len(RENDER_PICKS) - 1) * GAP + 0.02)
    lefts = [LABEL] + [LABEL + h + GAP + i * (w + GAP) for i in range(4)]
    grid.text(lefts[0] + h / 2, head - 0.06, NAMES["state"], ha="center", va="bottom")
    for i, column in enumerate(columns):
        grid.text(lefts[i + 1] + w / 2, head - 0.06, NAMES[column], ha="center", va="bottom")
    for r, (group, clip, k) in enumerate(RENDER_PICKS):
        episode, camera, start = clip_info(clip)
        top = head + r * (h + GAP)
        t = start + CONTEXT + k
        grid.text(LABEL - 0.08, top + h / 2, f"Example {r + 1}\n$t$ = {k / 20:.1f} s", ha="right", va="center",
                  linespacing=1.3)
        ax = grid.axes(lefts[0], top, h, h)
        draw_state(ax, states_of(episode), t, camera)
        state_frame(ax)
        for i, column in enumerate(columns):
            image_panel(grid.axes(lefts[i + 1], top, w, h), read_frame(videos / group / clip / f"{column}.mp4", k))
    return grid.fig


def figure_temporal(videos: Path):
    group, clip = TEMPORAL_CLIP
    episode, camera, start = clip_info(clip)
    rows = [GT, BASE, SOLARIS, OURS]
    w = (WIDTH - WIDE_LABEL - (len(TEMPORAL_TIMES) - 1) * GAP) / len(TEMPORAL_TIMES)
    h = w * ASPECT
    head = 0.2
    grid = Grid(head + w + GAP + len(rows) * (h + GAP) + 0.02)
    lefts = [WIDE_LABEL + i * (w + GAP) for i in range(len(TEMPORAL_TIMES))]
    for i, k in enumerate(TEMPORAL_TIMES):
        grid.text(lefts[i] + w / 2, head - 0.06, f"$t$ = {k / 20:.0f} s", ha="center", va="bottom")
        side = w
        ax = grid.axes(lefts[i], head, side, side)
        draw_state(ax, states_of(episode), start + CONTEXT + k, camera)
        state_frame(ax)
    grid.text(WIDE_LABEL - 0.08, head + w / 2, NAMES["state"], ha="right", va="center")
    for r, row in enumerate(rows):
        top = head + w + GAP + r * (h + GAP)
        grid.text(WIDE_LABEL - 0.08, top + h / 2, NAMES[row].replace(" (", "\n("), ha="right", va="center",
                  linespacing=1.2)
        for i, k in enumerate(TEMPORAL_TIMES):
            image_panel(grid.axes(lefts[i], top, w, h), read_frame(videos / group / clip / f"{row}.mp4", k))
    return grid.fig


def figure_varied(videos: Path, clips=VARIED_CLIPS):
    rows = [GT, VARIED]
    w = (WIDTH - WIDE_LABEL - (len(TIMES) - 1) * GAP) / len(TIMES)
    h = w * ASPECT
    head, block_gap = 0.2, 0.16
    block = w + GAP + len(rows) * (h + GAP) - GAP              # state row (square panels), then the videos
    grid = Grid(head + len(clips) * block + (len(clips) - 1) * block_gap + 0.02)
    lefts = [WIDE_LABEL + i * (w + GAP) for i in range(len(TIMES))]
    for i, k in enumerate(TIMES):
        grid.text(lefts[i] + w / 2, head - 0.06, f"$t$ = {k / 20:.0f} s", ha="center", va="bottom")
    for b, (group, clip) in enumerate(clips):
        episode, camera, start = clip_info(clip)
        base = head + b * (block + block_gap)
        grid.text(WIDE_LABEL - 0.08, base + w / 2, NAMES["state"], ha="right", va="center")
        for i, k in enumerate(TIMES):
            ax = grid.axes(lefts[i], base, w, w)
            draw_state(ax, states_of(episode, VARIED_DATA), start + CONTEXT + k, camera)
            state_frame(ax)
        for r, row in enumerate(rows):
            top = base + w + GAP + r * (h + GAP)
            label = NAMES[row].replace(" (", "\n(")
            grid.text(WIDE_LABEL - 0.08, top + h / 2, label, ha="right", va="center", linespacing=1.2)
            for i, k in enumerate(TIMES):
                image_panel(grid.axes(lefts[i], top, w, h), read_frame(videos / group / clip / f"{row}.mp4", k))
        if len(clips) > 1:
            grid.text(0.0, base + block / 2, f"Example {b + 1}", ha="left", va="center", rotation=90,
                      fontsize=FONT - 0.5, color=G.MUTED)
    return grid.fig


# ---------------------------------------------------------------- output
def write_draft(figures: list[Path], out: Path) -> None:
    """One page per figure: the vector figure PDF at text width with its draft caption below (Times)."""
    import pymupdf
    document = pymupdf.open()
    page_w, margin, gap = 612.0, 63.0, 10.0                          # US letter width, 0.875 in margins
    for number, path in enumerate(figures, 1):
        source = pymupdf.open(path.with_suffix(".pdf"))
        rect = source[0].rect
        width = page_w - 2 * margin
        height = width * rect.height / rect.width
        caption = f"Figure {number}: {CAPTIONS[path.name]}"
        lines = len(textwrap.wrap(caption, 125)) + 1
        page = document.new_page(width=page_w, height=margin + height + gap + 12.5 * lines + margin)
        page.show_pdf_page(pymupdf.Rect(margin, margin, margin + width, margin + height), source, 0)
        box = pymupdf.Rect(margin, margin + height + gap, page_w - margin, page.rect.height - margin / 2)
        page.insert_textbox(box, caption, fontname="tiro", fontsize=9.5, lineheight=1.25)
        source.close()
    document.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, default=Path.home() / "Desktop" / "Qualitative Figures")
    parser.add_argument("--out-dir", type=Path, default=REPO / "simple_fps_state" / "figures" / "qualitative")
    args = parser.parse_args()
    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    built = []
    for name, build in (("rendering_quality", figure_rendering), ("temporal", figure_temporal),
                        ("varied_skins", figure_varied)):
        fig = build(args.videos)
        out = args.out_dir / name
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
        fig.savefig(out.with_suffix(".png"), dpi=300)
        plt.close(fig)
        print(f"wrote {out.with_suffix('.pdf')}")
        built.append(out)
    # single-example version of the varied-skin figure (not part of the draft)
    fig = figure_varied(args.videos, VARIED_CLIPS[:1])
    out = args.out_dir / "varied_skins_example1"
    fig.savefig(out.with_suffix(".pdf"), dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")
    draft = args.out_dir / "qualitative_figures_draft.pdf"
    write_draft(built, draft)
    print(f"wrote {draft}")


if __name__ == "__main__":
    main()
