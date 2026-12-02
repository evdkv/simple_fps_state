"""Render one rollout as a GIF: predicted vs ground-truth state and their difference.

python simple_fps_state/scripts/rollout_gif.py --checkpoint checkpoints/simple_fps_v2/best.pt \
    --episode 0 --start 3000 --horizon 200 --out checkpoints/simple_fps_v2/rollout.gif

Whole games (frame 0 to the last frame, padded start window, 10x speed, map + timeline only):

python simple_fps_state/scripts/rollout_gif.py --full-game --episode all \
    --checkpoint checkpoints/simple_fps_paper_ablations/final/seed0/best.pt \
    --out-dir checkpoints/simple_fps_paper_ablations/final/seed0/full_game_gifs   # .mp4 with --format mp4

Each frame of a window GIF shows, at rollout step k (the model only ever sees its own predictions
after the 40-frame context window, which is padded if it reaches before frame 0; actions are the
recorded ones):
  * left: top-down map (x, z). Ground truth is a filled dot with a solid trail, the prediction is a
    hollow ring with a dashed trail, and a thin line joins them (the position error). The gray
    background is where players have been on this split, so it outlines the walls.
  * right: the formatted [4, 16] state for predicted, truth, and predicted minus truth.
  * bottom right: position error in metres per player, with a cursor at the current step.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simple_fps_state import rules as R
from simple_fps_state.data import Episodes, format_states, gather, load_split
from simple_fps_state.losses import rollout
from simple_fps_state.training import load_checkpoint

LABELS = ["x", "y", "z", "vx", "vy", "vz", "rx", "yaw", "rz", "pitch", "dead", "gnd", "pov", "dx", "dy", "dz"]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
TRAIL = 40  # frames of trail drawn behind each player
MAP = 10.5  # the arena is inside |x|, |z| <= 10.5


def trail(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x, z of a [T, 13] state run, broken (NaN) at respawn teleports so no line crosses the map."""
    x, z = positions[:, 0].copy(), positions[:, 2].copy()
    jump = np.hypot(np.diff(x), np.diff(z)) > 1.0
    x[1:][jump], z[1:][jump] = np.nan, np.nan
    return x, z


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) runs of True in a 1-D mask, for broken_barh."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]


def background(episodes) -> np.ndarray:
    """Floor plan from alive-player occupancy on this split, [z, x] image covering the arena."""
    states = episodes.states.reshape(-1, episodes.states.shape[-1])
    states = states[states[:, R.DEAD] < 0.5].numpy()
    counts, _, _ = np.histogram2d(states[:, 0], states[:, 2], bins=105, range=[[-MAP, MAP], [-MAP, MAP]])
    return (counts.T > 0).astype(np.float32)  # 1 = somebody stood here (floor), 0 = wall / outside


def render_full_game(name: str, truth: np.ndarray, predicted: np.ndarray, floor: np.ndarray, args) -> list:
    """truth, predicted: [frames, P, 13] indexed by frame (predicted[0] is the real frame 0)."""
    frames, players = truth.shape[:2]
    alive = (truth[..., R.DEAD] < 0.5) & (predicted[..., R.DEAD] < 0.5)
    error = np.where(alive, np.linalg.norm(predicted[..., :3] - truth[..., :3], axis=-1), np.nan)
    outside = (np.abs(predicted[..., 0]) > MAP) | (np.abs(predicted[..., 2]) > MAP) | (predicted[..., 1] < -1.0)
    outside &= alive
    minutes = np.arange(frames) * R.DT / 60.0

    fig = plt.figure(figsize=(13, 6.6), dpi=args.dpi)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[2.3, 1.0],
                            hspace=0.35, wspace=0.18, left=0.065, right=0.97, top=0.89, bottom=0.09)
    ax_map = fig.add_subplot(grid[:, 0])
    edge = MAP + 0.6
    ax_map.imshow(floor, extent=(-MAP, MAP, MAP, -MAP), cmap="gray", vmin=-2.5, vmax=1.0,
                  interpolation="nearest")  # floor near-white, walls mid gray
    ax_map.add_patch(plt.Rectangle((-MAP, -MAP), 2 * MAP, 2 * MAP, fill=False, ec="0.5", lw=0.8, ls=":"))
    ax_map.set_xlim(-edge, edge)
    ax_map.set_ylim(edge, -edge)  # -Z (Godot forward at yaw 0) points up
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("z (m)")
    ax_map.plot(*np.array(R.SPAWN_POINTS_XZ).T, "k+", ms=8, alpha=0.5)
    artists = []
    for p in range(players):
        c = COLORS[p]
        artists.append({
            "true_trail": ax_map.plot([], [], "-", color=c, lw=2, alpha=0.8)[0],
            "pred_trail": ax_map.plot([], [], "--", color=c, lw=1.5, alpha=0.9)[0],
            "link": ax_map.plot([], [], "-", color="k", lw=0.8)[0],
            "true_dot": ax_map.plot([], [], "o", color=c, ms=8)[0],
            "pred_dot": ax_map.plot([], [], "o", mfc="none", mec=c, mew=2, ms=12)[0],
            "away": ax_map.plot([], [], "s", mfc="none", mec="#b00000", mew=2.5, ms=13)[0],
            "away_text": ax_map.text(0, 0, "", color="#b00000", fontsize=8, fontweight="bold", ha="center"),
            "dead": ax_map.plot([], [], "x", color="k", ms=11, mew=2)[0],
        })
    key = [plt.Line2D([], [], marker="o", color="k", ls="-", lw=2, ms=7, label="truth"),
           plt.Line2D([], [], marker="o", mfc="none", mec="k", color="k", ls="--", mew=1.5, ms=9, label="predicted"),
           plt.Line2D([], [], marker="s", mfc="none", mec="#b00000", ls="none", mew=2, ms=9,
                      label="predicted, off map"),
           plt.Line2D([], [], marker="x", color="k", ls="none", mew=2, label="dead"),
           plt.Line2D([], [], marker="+", color="k", ls="none", alpha=0.5, label="spawn"),
           *[plt.Line2D([], [], color=c, lw=3, label=f"player {p}") for p, c in enumerate(COLORS)]]
    ax_map.legend(handles=key, loc="upper left", fontsize=7, ncol=3, framealpha=0.85)

    ax_err = fig.add_subplot(grid[0, 1])
    bins = frames // args.frame_step  # worst error per player in each GIF frame's time slice (dead: gap)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            peak = np.nanmax(error[: bins * args.frame_step].reshape(bins, args.frame_step, players), axis=1)
    peak_minutes = (np.arange(bins) + 1) * args.frame_step * R.DT / 60.0
    curves = [ax_err.plot([], [], color=COLORS[p], lw=0.9, alpha=0.9)[0] for p in range(players)]
    ax_err.set_yscale("log")
    ax_err.set_ylim(1e-3, max(2.0, float(np.nanmax(error)) * 1.5))
    ax_err.axhline(1.0, color="k", lw=0.8, ls=":")
    ax_err.set_xlim(0, minutes[-1])
    ax_err.set_ylabel("position error (m, log)")
    ax_err.set_title(f"worst error per player in each {args.frame_step * R.DT:g} s (resets at the true respawn)",
                     fontsize=9)
    ax_err.grid(alpha=0.3, which="major")

    ax_events = fig.add_subplot(grid[1, 1], sharex=ax_err)
    for p in range(players):
        ax_events.broken_barh([(minutes[a], b * R.DT / 60) for a, b in intervals(truth[:, p, R.DEAD] > 0.5)],
                              (p - 0.35, 0.7), color="0.55")
        ax_events.broken_barh([(minutes[a], b * R.DT / 60) for a, b in intervals(outside[:, p])],
                              (p - 0.35, 0.7), color="#b00000")
    ax_events.set_yticks(range(players), [f"player {p}" for p in range(players)], fontsize=8)
    for tick, color in zip(ax_events.get_yticklabels(), COLORS):
        tick.set_color(color)
    ax_events.set_ylim(players - 0.5, -0.5)
    ax_events.set_xlabel("game time (min)")
    ax_events.set_title("gray: dead (real deaths)    red: prediction off the map", fontsize=9)
    cursors = [ax.axvline(0, color="k", lw=1) for ax in (ax_err, ax_events)]
    title = fig.suptitle("", fontsize=11)

    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cumulative = [float(np.nanmedian(error[: f + 1])) if np.isfinite(error[: f + 1]).any() else 0.0
                          for f in range(0, frames, args.frame_step)]
    mode = "rules only" if args.rules_only else "model"
    images = []
    for n, f in enumerate(range(0, frames, args.frame_step)):
        lo = max(0, f - args.trail)
        for p, a in enumerate(artists):
            t_pos, p_pos = truth[f, p], predicted[f, p]
            a["true_trail"].set_data(*trail(truth[lo:f + 1, p]))
            a["pred_trail"].set_data(*trail(predicted[lo:f + 1, p]))
            off = bool(outside[f, p])
            shown = np.clip(p_pos[[0, 2]], -MAP - 0.3, MAP + 0.3)
            a["pred_dot"].set_data([] if off else [p_pos[0]], [] if off else [p_pos[2]])
            a["away"].set_data([shown[0]] if off else [], [shown[1]] if off else [])
            a["away_text"].set_text(f"{error[f, p]:.0f} m" if off else "")
            a["away_text"].set_position((float(np.clip(shown[0], -MAP + 0.8, MAP - 0.8)),
                                         float(shown[1] + (0.9 if shown[1] < 0 else -0.6))))
            a["link"].set_data([t_pos[0], shown[0]], [t_pos[2], shown[1]])
            dead = t_pos[R.DEAD] > 0.5
            a["dead"].set_data([t_pos[0]] if dead else [], [t_pos[2]] if dead else [])
            a["true_dot"].set_data([] if dead else [t_pos[0]], [] if dead else [t_pos[2]])
        median_now = cumulative[n]
        for p, curve in enumerate(curves):
            curve.set_data(peak_minutes[:n], np.clip(peak[:n, p], 1e-3, None))
        for cursor in cursors:
            cursor.set_xdata([minutes[f]])
        now = error[f][np.isfinite(error[f])]
        seconds = f * R.DT
        title.set_text(f"{args.split} episode {name}  |  {mode}, recorded actions, events={args.events}, "
                       f"from frame 0  |  {int(seconds // 60):02d}:{seconds % 60:04.1f} "
                       f"(frame {f}/{frames - 1})\nposition error now: mean {now.mean() if now.size else 0:.2f} m"
                       f"  |  median so far {median_now:.3f} m  |  players off map now: {int(outside[f].sum())}")
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return images


def save_frames(images: list, out: Path, fps: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".mp4":
        import cv2
        height, width = images[0].shape[:2]
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for image in images:
            writer.write(image[..., ::-1])
        writer.release()
        return
    sample = np.concatenate([images[i] for i in np.linspace(0, len(images) - 1, 6).astype(int)], 0)
    palette = Image.fromarray(sample).quantize(colors=128, method=Image.Quantize.MEDIANCUT,
                                                   dither=Image.Dither.NONE)
    frames = [Image.fromarray(image).quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


def full_games(model, episodes, args) -> None:
    indices = list(range(len(episodes.names))) if args.episode == "all" else [int(args.episode)]
    subset = episodes.subset(indices).to(args.device)
    count, frames = subset.states.shape[:2]
    e = torch.arange(count, device=args.device)
    batch = gather(subset, e, torch.zeros_like(e), model.window, frames - 1)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    with torch.no_grad():
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events=args.events, use_residual=not args.rules_only,
                            generator=generator)
    predicted = torch.cat([subset.states[:, :1], predicted], 1).cpu().numpy()
    truth = subset.states.cpu().numpy()
    floor = background(episodes if args.split == "train" else
                       Episodes(episodes.names, torch.cat([episodes.states, load_split(Path(args.data_root),
                                                                                       "train").states]),
                                episodes.actions))
    out_dir = Path(args.out_dir)
    for i, name in enumerate(subset.names):
        images = render_full_game(name, truth[i], predicted[i], floor, args)
        suffix = "_rules_only" if args.rules_only else ""
        out = out_dir / f"{args.split}_{name}_full_{args.events}{suffix}.{args.format}"
        save_frames(images, out, args.fps)
        alive = (truth[i, ..., R.DEAD] < 0.5) & (predicted[i, ..., R.DEAD] < 0.5)
        error = np.linalg.norm(predicted[i, ..., :3] - truth[i, ..., :3], axis=-1)[alive]
        print(f"wrote {out} ({len(images)} frames, {out.stat().st_size / 1e6:.1f} MB); position error median "
              f"{np.median(error):.3f} m, mean {error.mean():.2f} m, max {error.max():.1f} m", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/simple_fps_v2/best.pt")
    parser.add_argument("--data-root", default="dataset_custom_shared_skins")
    parser.add_argument("--split", default="test")
    parser.add_argument("--episode", default="0", help="index into the split; 'all' with --full-game")
    parser.add_argument("--start", type=int, default=3000,
                        help="last frame of the 40-frame context window (padded if < 39)")
    parser.add_argument("--horizon", type=int, default=200, help="rollout steps (20 per second)")
    parser.add_argument("--pov", type=int, default=0, help="camera slot used to format the 16-vector")
    parser.add_argument("--events", default="teacher", choices=["teacher", "sample", "argmax"],
                        help="teacher: real deaths/spawns (isolates motion); sample: model decides")
    parser.add_argument("--rules-only", action="store_true", help="disable the learned motion residual")
    parser.add_argument("--frame-step", type=int, default=2, help="render every n-th rollout step")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="checkpoints/simple_fps_v2/rollout.gif")
    full = parser.add_argument_group("--full-game: roll out from frame 0 to the end (map + timeline layout)")
    full.add_argument("--full-game", action="store_true")
    full.add_argument("--out-dir", default="checkpoints/simple_fps_paper_ablations/final/seed0/full_game_gifs")
    full.add_argument("--format", default="gif", choices=["gif", "mp4"])
    full.add_argument("--trail", type=int, default=60, help="frames of trail behind each player")
    full.add_argument("--dpi", type=int, default=64)
    args = parser.parse_args()

    model, norm, _ = load_checkpoint(Path(args.checkpoint), args.device)
    model.eval()
    episodes = load_split(Path(args.data_root), args.split)
    if args.full_game:
        if "--frame-step" not in sys.argv:
            args.frame_step = 10  # 0.5 s per GIF frame
        if "--fps" not in sys.argv:
            args.fps = 20.0       # 10x real time: a 10-minute game is a 1-minute GIF
        full_games(model, episodes, args)
        return
    args.episode = int(args.episode)
    window = model.window
    if not 0 <= args.start <= episodes.states.shape[1] - args.horizon - 1:
        raise SystemExit(f"--start must be in [0, {episodes.states.shape[1] - args.horizon - 1}]")
    one = episodes.subset([args.episode]).to(args.device)
    batch = gather(one, torch.zeros(1, dtype=torch.long, device=args.device),
                   torch.tensor([args.start], device=args.device), window, args.horizon)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    with torch.no_grad():
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events=args.events,
                            use_residual=not args.rules_only, generator=generator)[0]
    truth = batch["future_states"][0]
    context = batch["window"][0]

    pov = torch.tensor([args.pov], device=args.device)
    pred16 = format_states(predicted, pov, norm).cpu().numpy()      # [H, P, 16]
    true16 = format_states(truth, pov, norm).cpu().numpy()
    diff16 = pred16 - true16
    diff16[..., 7] = (np.angle(np.exp(1j * (pred16[..., 7] - true16[..., 7]) * float(norm.std[7])))
                      / float(norm.std[7]))                         # wrap yaw difference
    predicted, truth, context = predicted.cpu().numpy(), truth.cpu().numpy(), context.cpu().numpy()
    error = np.linalg.norm(predicted[..., :3] - truth[..., :3], axis=-1)  # [H, P] metres
    seconds = np.arange(1, args.horizon + 1) * R.DT

    occupancy = episodes.states[..., [0, 2]].reshape(-1, 2).numpy()
    occupancy = occupancy[episodes.states[..., R.DEAD].reshape(-1).numpy() < 0.5]

    fig = plt.figure(figsize=(14, 7.2), dpi=72)
    grid = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.25], height_ratios=[1, 1, 1, 1.2],
                            hspace=0.55, wspace=0.12, left=0.06, right=0.96, top=0.92, bottom=0.07)
    ax_map = fig.add_subplot(grid[:, 0])
    ax_map.hist2d(occupancy[:, 0], occupancy[:, 1], bins=210, range=[[-10.5, 10.5], [-10.5, 10.5]],
                  cmap="Greys", norm=LogNorm(), alpha=0.55)
    ax_map.set_xlim(-10.5, 10.5)
    ax_map.set_ylim(10.5, -10.5)  # -Z (Godot forward at yaw 0) points up
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("z (m)")
    ax_map.plot(*np.array(R.SPAWN_POINTS_XZ).T, "k+", ms=8, alpha=0.5, label="spawn points")

    artists = []
    for p in range(truth.shape[1]):
        c = COLORS[p]
        artists.append({
            "true_trail": ax_map.plot([], [], "-", color=c, lw=2, alpha=0.8)[0],
            "pred_trail": ax_map.plot([], [], "--", color=c, lw=1.5, alpha=0.9)[0],
            "link": ax_map.plot([], [], "-", color="k", lw=0.8)[0],
            "true_dot": ax_map.plot([], [], "o", color=c, ms=9)[0],
            "pred_dot": ax_map.plot([], [], "o", mfc="none", mec=c, mew=2, ms=13)[0],
            "true_aim": ax_map.plot([], [], "-", color=c, lw=1.5)[0],
            "dead": ax_map.plot([], [], "x", color="k", ms=12, mew=2)[0],
        })
    key = [plt.Line2D([], [], marker="o", color="k", ls="-", lw=2, ms=7, label="truth"),
           plt.Line2D([], [], marker="o", mfc="none", mec="k", color="k", ls="--", mew=1.5, ms=9, label="predicted"),
           plt.Line2D([], [], color="k", lw=0.8, label="error"),
           plt.Line2D([], [], marker="x", color="k", ls="none", mew=2, label="dead"),
           plt.Line2D([], [], marker="+", color="k", ls="none", alpha=0.5, label="spawn"),
           *[plt.Line2D([], [], color=c, lw=3, label=f"slot {p}") for p, c in enumerate(COLORS)]]
    ax_map.legend(handles=key, loc="upper left", fontsize=7, ncol=3, framealpha=0.85)
    title = fig.suptitle("")

    vlim = 3.0
    dlim = max(0.25, float(np.percentile(np.abs(diff16[..., :10]), 99)))
    heat = []
    for row, (name, data, lim, cmap) in enumerate([("predicted", pred16, vlim, "coolwarm"),
                                                    ("ground truth", true16, vlim, "coolwarm"),
                                                    ("predicted - truth", diff16, dlim, "PuOr_r")]):
        ax = fig.add_subplot(grid[row, 1])
        image = ax.imshow(data[0], cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_title(f"{name} (formatted 16-vector, normalized units)", fontsize=10)
        ax.set_xticks(range(16), LABELS, fontsize=8)
        ax.set_yticks(range(truth.shape[1]), [f"slot {p}" for p in range(truth.shape[1])], fontsize=8)
        for tick, color in zip(ax.get_yticklabels(), COLORS):
            tick.set_color(color)
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
        texts = [[ax.text(j, i, "", ha="center", va="center", fontsize=6.5) for j in range(16)]
                 for i in range(truth.shape[1])]
        heat.append((image, data, texts, lim))

    ax_err = fig.add_subplot(grid[3, 1])
    for p in range(truth.shape[1]):
        ax_err.plot(seconds, error[:, p], color=COLORS[p], lw=1.5, label=f"slot {p}")
    ax_err.set_xlim(0, seconds[-1])
    ax_err.set_ylim(0, max(0.05, float(error.max()) * 1.1))
    ax_err.set_xlabel("rollout time (s)")
    ax_err.set_ylabel("|pos error| (m)")
    ax_err.grid(alpha=0.3)
    ax_err.legend(fontsize=7, ncol=4, loc="upper left")
    cursor = ax_err.axvline(0, color="k", lw=1)

    frames = []
    full_true = np.concatenate([context, truth], 0)
    full_pred = np.concatenate([context, predicted], 0)
    mode = "rules only" if args.rules_only else "model"
    for k in range(0, args.horizon, args.frame_step):
        now = window + k  # index into full_* arrays
        lo = max(0, now - TRAIL)
        for p, a in enumerate(artists):
            t_pos, p_pos = full_true[now, p], full_pred[now, p]
            a["true_trail"].set_data(*trail(full_true[lo:now + 1, p]))
            a["pred_trail"].set_data(*trail(full_pred[max(lo, window - 1):now + 1, p]))
            a["link"].set_data([t_pos[0], p_pos[0]], [t_pos[2], p_pos[2]])
            a["true_dot"].set_data([t_pos[0]], [t_pos[2]])
            a["pred_dot"].set_data([p_pos[0]], [p_pos[2]])
            aim = R.forward_vector(torch.tensor(t_pos[R.YAW]), torch.tensor(0.0)).numpy()
            a["true_aim"].set_data([t_pos[0], t_pos[0] + 1.2 * aim[0]], [t_pos[2], t_pos[2] + 1.2 * aim[2]])
            dead = t_pos[R.DEAD] > 0.5
            a["dead"].set_data([t_pos[0]] if dead else [], [t_pos[2]] if dead else [])
        for image, data, texts, lim in heat:
            image.set_data(data[k])
            for i, row in enumerate(texts):
                for j, text in enumerate(row):
                    value = data[k, i, j]
                    text.set_text(f"{value:.2f}" if abs(value) >= 0.005 else "0")
                    text.set_color("white" if abs(value) > 0.6 * lim else "black")
        cursor.set_xdata([seconds[k]])
        title.set_text(f"{args.split} episode {one.names[0]}, frames {args.start + 1}..{args.start + args.horizon}"
                       f"  |  {mode}, events={args.events}  |  step {k + 1}/{args.horizon}"
                       f"  t={seconds[k]:.2f} s  |  mean pos error {error[k].mean():.3f} m")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    palette = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=int(1000 / args.fps), loop=0)
    print(f"wrote {out} ({len(frames)} frames); position error at end: "
          + ", ".join(f"slot {p} {error[-1, p]:.3f} m" for p in range(error.shape[1])))


if __name__ == "__main__":
    main()
