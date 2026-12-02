"""Paper figures of game states on the simple_rooms_v2 map, drawn top-down (x right, z up).

python simple_fps_state/scripts/game_state_figures.py [--episode 0] [--checkpoint .../final/seed0/best.pt]

Writes to simple_fps_state/figures/:
  game_states.{pdf,png}     (a) the map with its spawn points, (b-d) three recorded test states: a kill,
                            a dead player waiting to respawn, and a jump;
  rollout_states.{pdf,png}  ground truth vs the model rolled out on its own predictions for 1, 3 and 5 s
                            (recorded actions, real deaths and spawns imposed, as in the motion metrics).

The dataset has no map geometry, so the walls are reconstructed from where living players' centres go
(all train and test episodes). Centres stay within |x|, |z| <= 9.67 m and at least 0.43 m from the centre
lines of the inner cross, whose arms end at 3.8 m and whose outer stubs start at 6.2 m (four doorways
centred at +-5 m). Players are drawn as discs of radius 0.3 m, and the walls are drawn shrunk by the same
0.3 m, so a player touching a wall is drawn touching it; the true player radius is not in the data.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from simple_fps_state import rules as R  # noqa: E402
from simple_fps_state.data import gather, load_split  # noqa: E402
from simple_fps_state.losses import rollout  # noqa: E402
from simple_fps_state.model import HitModel  # noqa: E402
from simple_fps_state.training import load_checkpoint  # noqa: E402

# map, measured from player positions (see the module docstring)
REACH = 9.67          # player centres stay within |x|, |z| <= REACH
HALF = 0.43           # inner walls: player centres stay this far from the wall's centre line
ARM = 3.8             # the central cross reaches |x| or |z| = ARM
STUB = 6.2            # the outer wall stubs start at |x| or |z| = STUB
VIEW = 10.4           # drawn extent
BODY = 0.3            # drawn player radius; drawn walls are the measured extents shrunk by it
ROOM = REACH + BODY   # drawn inner face of the outer wall
WALL_HALF = HALF - BODY
ARM_TIP = ARM - BODY
STUB_START = STUB + BODY

PLAYER_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]     # Okabe-Ito, colour-blind safe
WALL, FLOOR, INK, MUTED = "#4A4A4A", "#F7F7F5", "#1E1E1E", "#6E6E6E"
PLAYER_RADIUS = BODY
ARROW = 1.5           # length of the view arrow in metres
TRAIL = 40            # frames of trail (2 s, the model's window)
SHOT_FRAMES = 3       # draw real shots fired in the last 3 frames


# ---------------------------------------------------------------- map
def in_wall(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The drawn walls."""
    inner_h = (np.abs(z) < WALL_HALF) & ((np.abs(x) < ARM_TIP) | (np.abs(x) > STUB_START))
    inner_v = (np.abs(x) < WALL_HALF) & ((np.abs(z) < ARM_TIP) | (np.abs(z) > STUB_START))
    return (np.abs(x) > ROOM) | (np.abs(z) > ROOM) | inner_h | inner_v


def draw_map(ax, spawns: bool = True, ticks: bool = False) -> None:
    ax.add_patch(Rectangle((-VIEW, -VIEW), 2 * VIEW, 2 * VIEW, facecolor=WALL, edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((-ROOM, -ROOM), 2 * ROOM, 2 * ROOM, facecolor=FLOOR, edgecolor="none", zorder=0))
    long = ROOM + 0.3 - STUB_START                             # stubs run into the outer wall
    h, a, s = WALL_HALF, ARM_TIP, STUB_START
    for x, z, w, d in ((-a, -h, 2 * a, 2 * h), (-h, -a, 2 * h, 2 * a),
                       (s, -h, long, 2 * h), (-s - long, -h, long, 2 * h),
                       (-h, s, 2 * h, long), (-h, -s - long, 2 * h, long)):
        ax.add_patch(Rectangle((x, z), w, d, facecolor=WALL, edgecolor="none", zorder=1))
    if spawns:
        sx, sz = np.array(R.SPAWN_POINTS_XZ).T
        ax.scatter(sx, sz, marker="D", s=7, facecolor="white", edgecolor=MUTED, linewidth=0.6, zorder=2)
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks([-5, 0, 5])
        ax.set_yticks([-5, 0, 5])
        ax.tick_params(labelsize=6, length=2, pad=1.5)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def scale_bar(ax, length: float = 5.0) -> None:
    x0, z0 = -ROOM + 0.6, -ROOM + 0.7
    ax.plot([x0, x0 + length], [z0, z0], color=INK, lw=1.2, solid_capstyle="butt", zorder=8)
    ax.text(x0 + length / 2, z0 + 0.3, f"{length:g} m", fontsize=5.5, ha="center", va="bottom", color=INK, zorder=8)


def ray_end(x: float, z: float, yaw: float, limit: float = 30.0, step: float = 0.05) -> tuple[float, float]:
    """Where a horizontal view ray from (x, z) first enters a wall."""
    distance = np.arange(step, limit, step)
    px, pz = x - np.sin(yaw) * distance, z - np.cos(yaw) * distance
    hit = np.flatnonzero(in_wall(px, pz))
    k = hit[0] if len(hit) else len(distance) - 1
    return float(px[k]), float(pz[k])


# ---------------------------------------------------------------- players
def heading(yaw: float) -> tuple[float, float]:
    return -np.sin(yaw), -np.cos(yaw)                         # Godot looks along -z; yaw about +y


def draw_trail(ax, xz: np.ndarray, colour: str, dashed: bool = False, lw: float = 1.0) -> None:
    """Fading trail; broken at respawn teleports."""
    for k in range(1, len(xz)):
        if np.hypot(*(xz[k] - xz[k - 1])) > 1.0:
            continue
        alpha = 0.15 + 0.75 * k / len(xz)
        ax.plot(xz[k - 1:k + 1, 0], xz[k - 1:k + 1, 1], color=colour, lw=lw, alpha=alpha,
                ls=(0, (2, 1.5)) if dashed else "-", solid_capstyle="round", zorder=3)


def draw_player(ax, state: np.ndarray, colour: str, hollow: bool = False, arrow: bool = True,
                dead_frames: int | None = None, arrow_length: float = ARROW) -> None:
    x, z = float(state[0]), float(state[2])
    if state[R.DEAD] > 0.5:
        ax.scatter([x], [z], marker="x", s=22, color=colour, linewidth=1.4, zorder=6)
        if dead_frames is not None:                            # label kept inside the map
            right, top = x > 0, z > 6
            ax.text(x + (-0.6 if right else 0.6), z + (-0.5 if top else 0.5),
                    f"{R.RESPAWN_FRAMES - dead_frames} frames\nto respawn", fontsize=5.0, color=colour,
                    ha="right" if right else "left", va="top" if top else "bottom", zorder=7, linespacing=1.0,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85))
        return
    airborne = state[R.GROUNDED] < 0.5
    ax.add_patch(Circle((x, z), PLAYER_RADIUS, facecolor="white" if hollow else colour, edgecolor=colour,
                        linewidth=1.0, zorder=6))
    if airborne:
        ax.add_patch(Circle((x, z), PLAYER_RADIUS + 0.28, facecolor="none", edgecolor=colour, linewidth=0.7,
                            ls=(0, (1.2, 1.0)), zorder=6))
    if arrow:
        dx, dz = heading(float(state[R.YAW]))
        ax.annotate("", xy=(x + arrow_length * dx, z + arrow_length * dz),
                    xytext=(x + PLAYER_RADIUS * dx, z + PLAYER_RADIUS * dz),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.0, mutation_scale=6,
                                    shrinkA=0, shrinkB=0), zorder=7)


def draw_shot(ax, origin: np.ndarray, yaw: float) -> None:
    x, z = float(origin[0]), float(origin[2])
    ex, ez = ray_end(x, z, yaw)
    ax.plot([x, ex], [z, ez], color=INK, lw=0.55, alpha=0.9, zorder=5)


# ---------------------------------------------------------------- data
def real_shots(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """[T, P] True where a fire press really fired (5-frame cooldown), replayed over the whole episode."""
    fired = torch.from_numpy((actions[..., R.FIRE] > 0) & (states[..., R.DEAD] < 0.5))[None]
    real, _ = HitModel.cooldown(fired)
    return real[0].numpy()


def dead_run(states: np.ndarray, t: int, p: int) -> int:
    run = 0
    while t - run >= 0 and states[t - run, p, R.DEAD] > 0.5:
        run += 1
    return run


def spread(state: np.ndarray) -> float:
    xz = state[:, [0, 2]]
    d = np.hypot(*(xz[:, None] - xz[None]).transpose(2, 0, 1))
    return float(d[~np.eye(len(xz), dtype=bool)].min())


def pick_snapshots(states: np.ndarray, actions: np.ndarray, start: int = 600) -> list[tuple[str, int]]:
    """Frames for the three situations: a kill (state just after the death, the shot still visible),
    a dead player half-way through the timer, and a player high in a jump. First match after `start`
    with the other players alive and all players at least 1.5 m apart."""
    dead = states[..., R.DEAD] > 0.5
    shots = real_shots(states, actions)
    frames = len(states)
    kill = dead_wait = jump = None
    for t in range(start, frames - 1):
        others_alive = lambda skip: all(not dead[t, q] for q in range(dead.shape[1]) if q != skip)
        if spread(states[t]) < 1.5:
            continue
        if kill is None:
            victims = np.flatnonzero(dead[t] & ~dead[t - 1])
            if len(victims) == 1 and others_alive(victims[0]) and shots[t - SHOT_FRAMES + 1:t + 1].any():
                kill = t
        if dead_wait is None:
            waiting = [p for p in range(dead.shape[1]) if dead[t, p] and dead_run(states, t, p) == 15]
            if len(waiting) == 1 and others_alive(waiting[0]) and t > (kill or 0) + 400:
                dead_wait = t
        if jump is None and t > (dead_wait or 0) + 400:
            high = (~dead[t]) & (states[t, :, 1] > 0.9)
            if high.sum() == 1 and not dead[t].any():
                jump = t
        if kill and dead_wait and jump:
            break
    return [("kill", kill), ("dead, waiting", dead_wait), ("jump", jump)]


def snapshot(ax, states: np.ndarray, actions: np.ndarray, shots: np.ndarray, t: int) -> None:
    draw_map(ax)
    players = states.shape[1]
    for p in range(players):
        lo = max(0, t - TRAIL)
        alive_from = lo
        for k in range(t, lo - 1, -1):                         # trail only since the last respawn / while alive
            if states[k, p, R.DEAD] > 0.5 and states[t, p, R.DEAD] < 0.5:
                alive_from = k + 1
                break
        draw_trail(ax, states[alive_from:t + 1, p][:, [0, 2]], PLAYER_COLOURS[p])
    for p in range(players):
        for k in range(t - SHOT_FRAMES + 1, t + 1):
            if shots[k, p]:
                draw_shot(ax, states[k - 1, p], float(states[k, p, R.YAW]))
    for p in range(players):
        draw_player(ax, states[t, p], PLAYER_COLOURS[p], dead_frames=dead_run(states, t, p) or None)


def legend_items(rollout_style: bool = False) -> list:
    items = [Line2D([], [], marker="o", ls="none", markersize=4.5, markerfacecolor=c, markeredgecolor=c,
                    label=f"player {p + 1}") for p, c in enumerate(PLAYER_COLOURS)]
    if rollout_style:
        items += [Line2D([], [], marker="o", ls="-", color=MUTED, markersize=4.5, markerfacecolor=MUTED,
                         label="ground truth"),
                  Line2D([], [], marker="o", ls=(0, (2, 1.5)), color=MUTED, markersize=4.5, markerfacecolor="white",
                         markeredgecolor=MUTED, label="model")]
    else:
        items += [Line2D([], [], color=MUTED, lw=1.0, label="last 2 s"),
                  Line2D([], [], color=INK, lw=0.6, label="shot"),
                  Line2D([], [], marker="x", ls="none", color=MUTED, markersize=4.5, markeredgewidth=1.2, label="dead"),
                  Line2D([], [], marker="o", ls="none", markersize=7, markerfacecolor="none", markeredgecolor=MUTED,
                         markeredgewidth=0.7, label="airborne")]
    items += [Line2D([], [], marker=r"$\rightarrow$", ls="none", color=MUTED, markersize=7, label="view direction"),
              Line2D([], [], marker="D", ls="none", markersize=3.2, markerfacecolor="white", markeredgecolor=MUTED,
                     label="spawn point")]
    return items


def setup_style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".pdf", {}), (".png", {"dpi": 300})):
        fig.savefig(out.with_suffix(suffix), bbox_inches="tight", pad_inches=0.02, **extra)
        print(f"wrote {out.with_suffix(suffix)}")


def clock(t: int) -> str:
    seconds = t * R.DT
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


# ---------------------------------------------------------------- figure 1: map and recorded states
def figure_states(states: np.ndarray, actions: np.ndarray, out: Path) -> None:
    shots = real_shots(states, actions)
    chosen = pick_snapshots(states, actions)
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.15), gridspec_kw=dict(wspace=0.06))
    draw_map(axes[0], ticks=True)
    axes[0].set_xlabel("x (m)", fontsize=6, labelpad=1)
    axes[0].set_ylabel("z (m)", fontsize=6, labelpad=0)
    for spine in axes[0].spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    axes[0].set_title("(a) map", fontsize=7, pad=3)
    for k, (ax, (name, t)) in enumerate(zip(axes[1:], chosen)):
        if t is None:
            raise RuntimeError(f"no frame found for {name}; try another --episode")
        snapshot(ax, states, actions, shots, t)
        ax.set_title(f"({'bcd'[k]}) {name}", fontsize=7, pad=3)
        ax.text(ROOM - 0.4, -ROOM + 0.35, clock(t), fontsize=5.3, color=MUTED, ha="right", va="bottom", zorder=8)
        print(f"  ({'bcd'[k]}) {name}: frame {t}")
    scale_bar(axes[1])
    fig.legend(handles=legend_items(), loc="upper center", ncol=10, fontsize=5.6, frameon=False,
               bbox_to_anchor=(0.5, 0.1), handletextpad=0.3, columnspacing=0.9, handlelength=1.6)
    save(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: rollout vs truth
@torch.no_grad()
def pick_rollout(model, episodes, episode: int, horizon: int, device) -> tuple[int, np.ndarray, np.ndarray]:
    """Among starts every 50 frames with nobody dead during the rollout and every player moving at least
    3 m, the one with the median 5 s position error (representative, not the best)."""
    states = episodes.states[episode].cpu().numpy()
    frames = states.shape[0]
    starts = []
    for t in range(200, frames - horizon - 1, 50):
        segment = states[t:t + horizon + 1]
        moved = np.hypot(*np.diff(segment[..., [0, 2]], axis=0).transpose(2, 0, 1)).sum(0)
        if not (segment[..., R.DEAD] > 0.5).any() and (moved > 3.0).all():
            starts.append(t)
    t = torch.tensor(starts, device=device)
    e = torch.full_like(t, episode)
    batch = gather(episodes, e, t, model.window, horizon)
    predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"], batch["future_states"],
                        events="teacher").cpu().numpy()
    truth = batch["future_states"].cpu().numpy()
    error = np.hypot(*(predicted[:, -1][..., [0, 2]] - truth[:, -1][..., [0, 2]]).transpose(2, 0, 1)).mean(-1)
    k = int(np.argsort(error)[len(error) // 2])
    print(f"  rollout: {len(starts)} candidate starts, median 5 s error {error[k]:.2f} m at frame {starts[k]}")
    return starts[k], predicted[k], truth[k]


def figure_rollout(model, episodes, episode: int, out: Path, device) -> None:
    horizon = 100
    start, predicted, truth = pick_rollout(model, episodes, episode, horizon, device)
    states = episodes.states[episode].cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), gridspec_kw=dict(wspace=0.05))
    for ax, seconds in zip(axes, (1, 3, 5)):
        k = int(seconds / R.DT) - 1                                  # index into the rollout
        draw_map(ax)
        for p in range(states.shape[1]):
            colour = PLAYER_COLOURS[p]
            true_path = np.concatenate([states[start:start + 1, p], truth[:k + 1, p]])[:, [0, 2]]
            model_path = np.concatenate([states[start:start + 1, p], predicted[:k + 1, p]])[:, [0, 2]]
            draw_trail(ax, true_path, colour, lw=1.1)
            draw_trail(ax, model_path, colour, dashed=True, lw=1.1)
            ax.scatter([states[start, p, 0]], [states[start, p, 2]], s=6, color=colour, zorder=5, marker="s")
        for p in range(states.shape[1]):
            draw_player(ax, truth[k, p], PLAYER_COLOURS[p])
            draw_player(ax, predicted[k, p], PLAYER_COLOURS[p], hollow=True, arrow=False)
        error = np.hypot(*(predicted[k][:, [0, 2]] - truth[k][:, [0, 2]]).T).mean()
        ax.set_title(f"+{seconds} s  (mean error {error:.2f} m)", fontsize=7, pad=3)
        print(f"  +{seconds} s: mean position error {error:.3f} m")
    scale_bar(axes[0])
    items = legend_items(rollout_style=True)
    items.insert(6, Line2D([], [], marker="s", ls="none", markersize=3, color=MUTED, label="start"))
    fig.legend(handles=items, loc="upper center", ncol=len(items), fontsize=5.8, frameon=False,
               bbox_to_anchor=(0.5, 0.1), handletextpad=0.3, columnspacing=1.0, handlelength=2.0)
    print(f"  rollout from t = {clock(start)} (frame {start}) of test episode {episode}")
    save(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3: five states in, one state out
def ray_miss(state: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Horizontal distance of the view ray of `state` from `target`'s axis, and the distance along it."""
    dx, dz = heading(float(state[R.YAW]))
    offset = target[[0, 2]] - state[[0, 2]]
    along = offset[0] * dx + offset[1] * dz
    return abs(offset[0] * dz - offset[1] * dx) if along > 0 else np.inf, along


def crop_of(xz: np.ndarray, margin: float = 1.4) -> tuple[np.ndarray, float]:
    """Square crop (centre, half side) around the given (x, z) points."""
    centre = (xz.min(0) + xz.max(0)) / 2
    return centre, max(3.0, float((xz.max(0) - xz.min(0)).max()) / 2 + margin)


def wall_fraction(centre: np.ndarray, half: float) -> float:
    """Share of the crop covered by drawn walls (inside the room)."""
    g = np.linspace(-half, half, 60)
    x, z = np.meshgrid(centre[0] + g, centre[1] + g)
    inside = (np.abs(x) < ROOM) & (np.abs(z) < ROOM)
    return float((in_wall(x, z) & inside).mean())


@torch.no_grad()
def pick_transition(model, episodes, device, inputs: int = 5, max_side: float = 11.0):
    """A kill to show the transition t -> t+1 on, over all test episodes: a single victim dies at t+1 and
    nobody else is dead, the killing shot (the real shot of the last 4 frames whose ray passes closest to
    the victim) comes from 2-7 m away, all four players and an inner wall fit in one crop of at most
    `max_side` m, and the model's death probability exceeds 0.5. Of these, the one with the smallest crop."""
    candidates = []
    for episode in range(episodes.states.shape[0]):
        states = episodes.states[episode].cpu().numpy()
        actions = episodes.actions[episode].cpu().numpy()
        shots = real_shots(states, actions)
        dead = states[..., R.DEAD] > 0.5
        for t1 in range(200, len(states)):
            victims = np.flatnonzero(dead[t1] & ~dead[t1 - 1])
            if len(victims) != 1 or dead[t1 - inputs:t1].any() or dead[t1, np.arange(4) != victims[0]].any():
                continue
            centre, half = crop_of(states[t1 - inputs:t1 + 1][..., [0, 2]].reshape(-1, 2))
            if 2 * half > max_side or wall_fraction(centre, half) < 0.02:
                continue
            victim = int(victims[0])
            best = (np.inf, None)
            for k in range(t1 - 3, t1 + 1):
                for p in np.flatnonzero(shots[k]):
                    if p != victim:
                        miss, along = ray_miss(states[k, p], states[k, victim])
                        if miss < best[0] and 2.0 <= along <= 7.0:
                            best = (miss, int(p))
            if best[1] is not None and best[0] <= 0.5:
                candidates.append((2 * half, episode, t1 - 1, best[1], victim))
    print(f"  transition: {len(candidates)} kills with all players and a wall in view")
    for side, episode, t, shooter, victim in sorted(candidates):
        batch = gather(episodes, torch.tensor([episode], device=device), torch.tensor([t], device=device),
                       model.window, 1)
        out = model.step(batch["window"], batch["actions"], batch["future_actions"][:, 0], mode="argmax")
        probability = torch.sigmoid(out["death_logit"])[0].cpu().numpy()
        if probability[victim] > 0.5:
            return episode, t, shooter, victim, out["next"][0].cpu().numpy(), probability
    raise RuntimeError("no suitable kill found; relax max_side")


def figure_transition(model, episodes, out: Path, device, inputs: int = 5) -> None:
    episode, t, shooter, victim, predicted, probability = pick_transition(model, episodes, device, inputs)
    states = episodes.states[episode].cpu().numpy()
    actions = episodes.actions[episode].cpu().numpy()
    shots = real_shots(states, actions)
    frames = list(range(t - inputs + 1, t + 2))
    # one square crop for every panel, around all players
    centre, half = crop_of(np.concatenate([states[frames[:-1]][..., [0, 2]].reshape(-1, 2), predicted[:, [0, 2]]]))
    arrow_length = 1.3
    shown = [p for p in range(states.shape[1])
             if (np.abs(states[frames][:, p][:, [0, 2]] - centre) < half).all(-1).any()]

    fig = plt.figure(figsize=(7.16, 1.72))
    grid = fig.add_gridspec(1, inputs + 2, width_ratios=[1] * inputs + [0.32, 1], wspace=0.05)
    axes = [fig.add_subplot(grid[0, k]) for k in range(inputs)] + [fig.add_subplot(grid[0, inputs + 1])]
    for ax, frame in zip(axes, frames):
        output = frame == t + 1
        draw_map(ax, spawns=False)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] - half, centre[1] + half)
        state = predicted if output else states[frame]
        for p in range(state.shape[0]):
            if shots[frame, p]:                    # a real shot fired on the way into this frame
                draw_shot(ax, states[frame - 1, p], float(state[p, R.YAW]))
        for p in range(state.shape[0]):
            draw_player(ax, state[p], PLAYER_COLOURS[p], arrow_length=arrow_length)
        offset = frame - t
        ax.set_title("$t$" if offset == 0 else f"$t{offset:+d}$" + (" (model)" if output else ""),
                     fontsize=7, pad=2.5)
        if output:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(INK)
                spine.set_linewidth(1.2)
            ax.text(0.62, 0.95, f"P(dies) = {probability[victim]:.2f}", fontsize=5.5,
                    ha="center", va="top", color=PLAYER_COLOURS[victim], zorder=8, transform=ax.transAxes,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9))
    # scale bar in the first panel
    ax = axes[0]
    x0, z0 = centre[0] - half + 0.1, centre[1] - half - 0.55          # just below the first panel
    ax.plot([x0, x0 + 1.0], [z0, z0], color=INK, lw=1.2, solid_capstyle="butt", zorder=8, clip_on=False)
    ax.text(x0 + 1.25, z0, "1 m", fontsize=5.5, ha="left", va="center", color=INK, zorder=8)
    # arrow from the input states to the predicted one
    spacer = fig.add_subplot(grid[0, inputs])
    spacer.axis("off")
    spacer.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=8))
    items = [h for h in legend_items() if h.get_label() not in ("last 2 s", "spawn point")
             and not (h.get_label().startswith("player ") and int(h.get_label()[7:]) - 1 not in shown)]
    fig.legend(handles=items, loc="upper center", ncol=len(items), fontsize=5.6, frameon=False,
               bbox_to_anchor=(0.5, 0.2), handletextpad=0.3, columnspacing=0.9, handlelength=1.6)
    print(f"  transition: test episode {episode}, frames {frames[0]}..{t} -> {t + 1} ({clock(t + 1)}), shooter player {shooter + 1}, "
          f"victim player {victim + 1}, P(dies) = {probability[victim]:.3f}; crop {2 * half:.1f} m")
    save(fig, out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    parser.add_argument("--episode", type=int, default=0, help="test episode index")
    parser.add_argument("--out-dir", type=Path, default=REPO / "simple_fps_state" / "figures")
    args = parser.parse_args()
    setup_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, state = load_checkpoint(args.checkpoint, device)
    model.eval()
    episodes = load_split(REPO / state["config"]["data"]["root"], "test").to(device)
    states = episodes.states[args.episode].cpu().numpy()
    actions = episodes.actions[args.episode].cpu().numpy()
    print(f"test episode {args.episode} ({episodes.names[args.episode]})")
    figure_states(states, actions, args.out_dir / "game_states")
    figure_rollout(model, episodes, args.episode, args.out_dir / "rollout_states", device)
    figure_transition(model, episodes, args.out_dir / "transition", device)


if __name__ == "__main__":
    main()
