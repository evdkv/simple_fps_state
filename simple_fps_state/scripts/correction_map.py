"""Where on the map the motion MLP corrects the physics prior, measured on the test episodes.

python simple_fps_state/scripts/correction_map.py [--checkpoint .../final/seed0/best.pt]

Every test frame of every living player is run one step with teacher forcing (real history, real
deaths and spawns), and the size of the learned correction is averaged per 0.25 m cell at the player's
position: |sigma_v * dv| in m/s and |sigma_p * dp| in cm. Respawn frames and frames on which the player
dies are left out, as in the training loss. Writes simple_fps_state/figures/correction_map.{pdf,svg,png}.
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
from matplotlib.colors import ListedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from simple_fps_state import rules as R  # noqa: E402
from simple_fps_state.data import gather, load_split  # noqa: E402
from simple_fps_state.losses import teacher_events, transition_masks  # noqa: E402
from simple_fps_state.training import load_checkpoint  # noqa: E402

EXTENT = 10.5
CELL = 0.25
MIN_SAMPLES = 20          # cells with fewer test samples are left blank


@torch.no_grad()
def corrections(model, episodes, batch_size: int = 4096):
    """Per living-player transition: position (x, z) and correction sizes in m/s and m."""
    count, frames = episodes.states.shape[:2]
    e_all = torch.arange(count, device=episodes.states.device).repeat_interleave(frames - 1)
    t_all = torch.arange(frames - 1, device=episodes.states.device).repeat(count)
    xz, dv, dp = [], [], []
    for start in range(0, len(e_all), batch_size):
        e, t = e_all[start:start + batch_size], t_all[start:start + batch_size]
        batch = gather(episodes, e, t, model.window, 1)
        current, target = batch["window"][:, -1], batch["future_states"][:, 0]
        out = model.step(batch["window"], batch["actions"], batch["future_actions"][:, 0],
                         events=teacher_events(current, target), compute_events=False)
        keep = transition_masks(out, current, target)["velocity"] & ~out["respawning"]
        xz.append(current[..., [0, 2]][keep].cpu())
        dv.append((out["velocity_correction"] * model.velocity_residual_std).norm(dim=-1)[keep].cpu())
        dp.append((out["position_correction"] * model.position_residual_std).norm(dim=-1)[keep].cpu())
    return torch.cat(xz).numpy(), torch.cat(dv).numpy(), torch.cat(dp).numpy()


def cell_means(xz, values):
    edges = np.arange(-EXTENT, EXTENT + 1e-6, CELL)
    total, _, _ = np.histogram2d(xz[:, 1], xz[:, 0], bins=(edges, edges), weights=values)  # rows z, cols x
    samples, _, _ = np.histogram2d(xz[:, 1], xz[:, 0], bins=(edges, edges))
    mean = np.divide(total, samples, out=np.zeros_like(total), where=samples > 0)
    return np.ma.masked_where(samples < MIN_SAMPLES, mean)


def panel(ax, fig, grid, occupancy, label, vmax):
    # walls: cells nobody stood in during training (the hit model's occupancy grid), drawn dark grey
    walls = np.ma.masked_where(occupancy > 0.5, np.ones_like(occupancy))
    ax.imshow(walls, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower",
              cmap=ListedColormap(["#5A5A5A"]), interpolation="nearest", zorder=1)
    image = ax.imshow(grid, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower", cmap="Reds",
                      vmin=0.0, vmax=vmax, interpolation="nearest", zorder=2)
    ax.set_facecolor("white")
    ax.set_xlim(-EXTENT, EXTENT)
    ax.set_ylim(-EXTENT, EXTENT)
    ax.set_aspect("equal")
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_yticks([-10, -5, 0, 5, 10])
    ax.tick_params(labelsize=6.5, length=2)
    ax.set_xlabel("x (m)", fontsize=7)
    ax.set_ylabel("z (m)", fontsize=7)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, extend="max")
    bar.ax.tick_params(labelsize=6.5, length=2)
    bar.set_label(label, fontsize=7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    parser.add_argument("--out", type=Path, default=REPO / "simple_fps_state" / "figures" / "correction_map")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, state = load_checkpoint(args.checkpoint, device)
    model.eval()
    episodes = load_split(REPO / state["config"]["data"]["root"], "test").to(device)
    xz, dv, dp = corrections(model, episodes)
    occupancy = model.hit.occupancy[0, 0].cpu().numpy()

    velocity_grid, position_grid = cell_means(xz, dv), cell_means(xz, 100.0 * dp)
    print(f"{len(dv)} transitions; mean correction {dv.mean():.3f} m/s, {100 * dp.mean():.2f} cm; "
          f"cells shown {int((~velocity_grid.mask).sum())}")
    for name, values in (("velocity m/s", dv), ("position cm", 100 * dp)):
        print(f"  {name}: median {np.median(values):.3f}, 90th {np.percentile(values, 90):.3f}, "
              f"99th {np.percentile(values, 99):.3f}")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.3), constrained_layout=True)
    panel(axes[0], fig, velocity_grid, occupancy, "mean velocity correction (m/s)",
          float(np.percentile(velocity_grid.compressed(), 98)))
    panel(axes[1], fig, position_grid, occupancy, "mean position correction (cm)",
          float(np.percentile(position_grid.compressed(), 98)))
    axes[0].set_title("Velocity", fontsize=8)
    axes[1].set_title("Position", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(suffix), bbox_inches="tight", pad_inches=0.02, **extra)
        print(f"wrote {args.out.with_suffix(suffix)}")


if __name__ == "__main__":
    main()
