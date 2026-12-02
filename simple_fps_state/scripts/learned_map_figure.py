"""The motion MLP's learned map: a 16-channel feature grid over the floor (0.25 m cells).

python simple_fps_state/scripts/learned_map_figure.py [--checkpoint .../final/seed0/best.pt]

The grid starts as random noise (std 0.1) and most of it is never pushed far from there, so the figure
shows what training changed: trained minus initial values. The initial grid is rebuilt from the training
seed (checked on cells no player reaches, which training leaves untouched apart from weight decay).
Left: the first three principal components of that change as red, green and blue. Right: the change in
every channel (diverging colours, zero = white). Cells no player stood in during training (walls and
outside the map) are grey. Writes simple_fps_state/figures/learned_map.{pdf,png}.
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

EXTENT = 10.5
UNUSED = np.array([0.55, 0.55, 0.55])


def load(checkpoint: Path):
    """Learned change of the map grid (trained - initial) and the mask of cells players stood in."""
    from simple_fps_state.model import SimpleFPSStateModel
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = state["model"]
    trained = weights["motion_map.grid"][0]                             # [C, cells, cells], row = z, col = x
    torch.manual_seed(state["config"]["train"]["seed"])                 # as scripts/train.py before building
    initial = SimpleFPSStateModel(**state["config"]["model"]).motion_map.grid.detach()[0]
    untouched = (trained[:, :2, :2] - initial[:, :2, :2]).abs().max().item()
    if untouched > 1e-2:
        raise RuntimeError(f"could not rebuild the initial map grid (corner cells differ by {untouched:.3f})")
    grid = (trained - initial).numpy()
    occupancy = weights["hit.occupancy"][0, 0].numpy()                  # 0.125 m cells, 1 = open floor
    cells = grid.shape[-1]
    # the map grid is sampled with align_corners=True: cell centres at linspace(-extent, extent)
    centres = np.linspace(-EXTENT, EXTENT, cells)
    index = np.clip(((centres + EXTENT) / (2 * EXTENT) * occupancy.shape[0]).astype(int), 0, occupancy.shape[0] - 1)
    used = occupancy[np.ix_(index, index)] > 0.5
    return grid, used


def principal_components(grid, used, count=3):
    features = grid[:, used].T                                          # [used cells, C]
    features = features - features.mean(0)
    _, singular, vt = np.linalg.svd(features, full_matrices=False)
    explained = singular ** 2 / (singular ** 2).sum()
    scores = np.zeros((grid.shape[1], grid.shape[2], count))
    scores[used] = features @ vt[:count].T
    return scores, explained


def rgb_image(scores, used):
    image = np.empty(scores.shape)
    for k in range(scores.shape[-1]):
        low, high = np.percentile(scores[used, k], [2, 98])
        image[..., k] = np.clip((scores[..., k] - low) / (high - low), 0, 1)
    image[~used] = UNUSED
    return image


def show(ax, image, **kwargs):
    ax.imshow(image, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower", interpolation="nearest", **kwargs)
    ax.set_xlim(-EXTENT, EXTENT)
    ax.set_ylim(-EXTENT, EXTENT)
    ax.set_aspect("equal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    parser.add_argument("--out", type=Path, default=REPO / "simple_fps_state" / "figures" / "learned_map")
    args = parser.parse_args()

    grid, used = load(args.checkpoint)
    scores, explained = principal_components(grid, used)
    print(f"{grid.shape[0]} channels, {grid.shape[1]}x{grid.shape[2]} cells, {used.sum()} used; "
          f"variance explained by PC1-3: {', '.join(f'{100 * e:.0f}%' for e in explained[:3])}")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.16, 3.55))
    left = fig.add_axes((0.045, 0.1, 0.43, 0.8))
    show(left, rgb_image(scores, used))
    left.set_title(f"Learned change: first three principal components as RGB\n"
                   f"({100 * explained[:3].sum():.0f}% of the variance)", fontsize=7.5)
    left.set_xticks([-10, -5, 0, 5, 10])
    left.set_yticks([-10, -5, 0, 5, 10])
    left.tick_params(labelsize=6, length=2)
    left.set_xlabel("x (m)", fontsize=6.5)
    left.set_ylabel("z (m)", fontsize=6.5, labelpad=1)

    fig.text(0.745, 0.935, "Learned change in each of the 16 channels", fontsize=7.5, ha="center", va="center")
    size, gap, x0, y0 = 0.105, 0.0075, 0.53, 0.07
    for channel in range(grid.shape[0]):
        row, col = divmod(channel, 4)
        ax = fig.add_axes((x0 + col * (size + gap) * 1.0, y0 + (3 - row) * (size * 1.92 + gap * 1.92) * 0.98,
                           size, size * 1.92 * 0.98 / 0.98 * 0.98))
        values = grid[channel] - grid[channel][used].mean()
        limit = np.percentile(np.abs(values[used]), 98)
        colours = plt.get_cmap("RdBu_r")((values / limit + 1) / 2)[..., :3]
        colours[~used] = UNUSED
        show(ax, colours)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
        ax.text(-EXTENT + 0.6, EXTENT - 0.6, str(channel + 1), fontsize=5.5, va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.8))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(suffix), bbox_inches="tight", pad_inches=0.02, **extra)
        print(f"wrote {args.out.with_suffix(suffix)}")


if __name__ == "__main__":
    main()
