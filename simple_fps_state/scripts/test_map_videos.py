"""Top-down map videos of the state model on the test episodes: motion error and the hit model.

python simple_fps_state/scripts/test_map_videos.py [--checkpoint .../final/seed0/best.pt] [--out DIR]
    [--only motion|hit] [--episodes 0,3] [--frames N] [--workers 6]

Two videos per test episode (the 11 deduplicated test episodes), 1280x720 at 20 fps (real time, every frame):

motion_error/<nn>_<episode>.mp4
    The model replays the whole episode from frame 0 (padded 40-frame window) with the recorded actions and
    the real deaths and spawn points, feeding back its own states: the setting of the paper's "episode"
    columns. Filled dots are the recorded positions, rings the predicted ones, a line joins each pair and a
    tag gives the error. Error resets at each real respawn. Right: per-player error and time since spawn,
    the running median, how many lives have exceeded 1 m, and the error over the whole episode.

hit_model/<nn>_<episode>.mp4
    The hit model scored on the recorded states, one frame ahead (the setting of the AP column): on each frame
    every living player gets p(dies on the next frame) from the shots in its window. Rays are the real shots
    (presses outside the 5-frame cooldown) leaving this frame, drawn in the shooter's colour; a ray that passes
    within 0.45 m of a living body with no wall in between ends on that body and is drawn thick. A red halo
    and a tag show p(death) >= 5%; a real death is tagged with the probability given the frame before.
    Right: per-player and total deaths vs expected so far, and the last 15 s of p(death).

The map, colours and tags are those of ete_map_grid.py (+x right, +z down).
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_fps_state import rules as R  # noqa: E402
from simple_fps_state.data import gather, load_split  # noqa: E402
from simple_fps_state.losses import rollout, teacher_events  # noqa: E402
from simple_fps_state.training import load_checkpoint  # noqa: E402
import game_state_figures as G  # noqa: E402
import ete_map_grid as E  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W, H = 1280, 720
MAP = 700                                   # map side in pixels
MAP_X, MAP_Y = 10, 10
SS = E.SS
PANEL_X = MAP_X + MAP + 24                  # right panel
PANEL_W = W - PANEL_X - 16
FPS = 20
TRAIL = 40
SPLIT = 1.0                                 # m; a life "splits" once its error exceeds this
HIT_MISS, HIT_TOP = 0.45, 1.8               # on-target ray: within this of the body axis, below this height
SHOT_FADE = 4                               # frames a shot ray stays on screen
HAZARD_SPAN = 300                           # frames of p(death) in the scrolling plot (15 s)
TRACER = (0, 200, 255)                      # BGR yellow-orange for shots on target
TAG_P = 0.05                                # tag players with p(death) at least this
KILL_FRAMES = 20                            # frames a real death stays tagged
RED = (40, 40, 215)
INK_BGR = (235, 235, 235)
MUTED_BGR = (160, 160, 160)
FONT, BOLD = E.FONT_PATH, E.BOLD_FONT_PATH


# ---------------------------------------------------------------- model outputs
@torch.no_grad()
def compute(checkpoint: Path, data_root: Path, device: str, frames: int | None, only: set) -> list[dict]:
    model, _, _ = load_checkpoint(checkpoint, device)
    model.eval()
    episodes = load_split(data_root, "test").to(device)
    count, total = episodes.states.shape[:2]
    total = min(total, frames) if frames else total
    out = [{"name": n, "truth": episodes.states[i, :total].cpu().numpy(),
            "actions": episodes.actions[i, :total].cpu().numpy()} for i, n in enumerate(episodes.names)]
    e = torch.arange(count, device=device)
    if "motion" in only:
        started = time.time()
        batch = gather(episodes, e, torch.zeros_like(e), model.window, total - 1)
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events="teacher")
        predicted = torch.cat([episodes.states[:, :1], predicted], 1).cpu().numpy()
        for i in range(count):
            out[i]["predicted"] = predicted[i]
        print(f"replayed {count} episodes x {total} frames in {time.time() - started:.0f} s", flush=True)
    if "hit" in only:
        started = time.time()
        hazard = np.full((count, total, episodes.states.shape[2]), np.nan, np.float32)
        starts = torch.arange(0, total - 1, device=device)
        for i in range(count):
            for lo in range(0, len(starts), 4096):
                t = starts[lo:lo + 4096]
                one = gather(episodes, torch.full_like(t, i), t, model.window, 1)
                current, target = one["window"][:, -1], one["future_states"][:, 0]
                result = model.step(one["window"], one["actions"], one["future_actions"][:, 0],
                                    events=teacher_events(current, target), use_residual=False)
                p = torch.sigmoid(result["death_logit"])
                p = torch.where(current[..., R.DEAD] < 0.5, p, torch.full_like(p, float("nan")))
                hazard[i, t.cpu().numpy()] = p.cpu().numpy()
        for i in range(count):
            out[i]["hazard"] = hazard[i]
        print(f"scored p(death) on {count} episodes in {time.time() - started:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------- drawing helpers
def pt(x, z, size: int):
    return tuple(int(round(v * 16)) for v in E.to_px(x, z, size))             # 4 fractional bits


def font(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def frame_base(title: str, subtitle: list[str], legend: list[tuple[str, str]]) -> tuple[np.ndarray, int]:
    """Black frame with the map background, title, subtitle and legend; returns it and the y below."""
    image = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((PANEL_X, 14), title, font=font(26, True), fill=(255, 255, 255))
    y = 52
    for line in subtitle:
        draw.text((PANEL_X, y), line, font=font(15), fill=(175, 175, 175))
        y += 20
    y += 8
    for symbol, text in legend:
        draw.text((PANEL_X + 34, y), text, font=font(15), fill=(220, 220, 220))
        legend_symbol(draw, symbol, PANEL_X + 14, y + 9)
        y += 22
    out = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    background = E.map_background(MAP * SS)
    out[MAP_Y:MAP_Y + MAP, MAP_X:MAP_X + MAP] = cv2.resize(background, (MAP, MAP),
                                                           interpolation=cv2.INTER_AREA).astype(np.uint8)
    return out, y


def legend_symbol(draw: ImageDraw.ImageDraw, symbol: str, x: int, y: int) -> None:
    grey, white = (200, 200, 200), (255, 255, 255)
    if symbol == "dot":
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=grey, outline=(30, 30, 30), width=2)
    elif symbol == "ring":
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=grey, width=3)
    elif symbol == "link":
        draw.line((x - 12, y, x + 12, y), fill=white, width=2)
    elif symbol == "red_link":
        draw.line((x - 12, y, x + 12, y), fill=(215, 40, 40), width=3)
    elif symbol == "x":
        draw.line((x - 6, y - 6, x + 6, y + 6), fill=grey, width=3)
        draw.line((x - 6, y + 6, x + 6, y - 6), fill=grey, width=3)
    elif symbol == "tag":
        draw.rectangle((x - 12, y - 7, x + 12, y + 7), fill=grey, outline=(30, 30, 30))
    elif symbol == "ray":
        draw.line((x - 14, y, x + 14, y), fill=grey, width=1)
    elif symbol == "hit_ray":
        draw.line((x - 14, y, x + 14, y), fill=(30, 30, 30), width=6)
        draw.line((x - 14, y, x + 14, y), fill=(255, 200, 0), width=4)
        draw.ellipse((x + 10, y - 4, x + 18, y + 4), fill=(255, 200, 0), outline=(30, 30, 30))
    elif symbol == "halo":
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(215, 40, 40), width=3)
    elif symbol == "kill":
        draw.rectangle((x - 12, y - 7, x + 12, y + 7), fill=(170, 25, 25), outline=(30, 30, 30))


def trail(image: np.ndarray, seg: np.ndarray, colour: np.ndarray, dashed: bool) -> None:
    """Fading trail of a [k, 13] state run ending now, cut at the last death and at teleports."""
    size = image.shape[0]
    alive = seg[:, R.DEAD] < 0.5
    if not alive[-1]:
        return
    start = np.flatnonzero(~alive).max() + 1 if (~alive).any() else 0
    for k in range(start + 1, len(seg)):
        if dashed and k % 2:
            continue
        a, b = seg[k - 1], seg[k]
        if np.hypot(b[0] - a[0], b[2] - a[2]) > 1.0:
            continue
        w = 0.15 + 0.75 * k / len(seg)
        c = (E.FLOOR * (1 - w) + colour * w).tolist()
        cv2.line(image, pt(a[0], a[2], size), pt(b[0], b[2], size), c, 2 * SS, cv2.LINE_AA, shift=4)


def cross(image: np.ndarray, x: float, z: float, colour) -> None:
    size = image.shape[0]
    m = size / (2 * G.VIEW)
    d = 0.28 * m * 16
    cx, cz = pt(x, z, size)
    for sx in (1, -1):
        cv2.line(image, (int(cx - d), int(cz - sx * d)), (int(cx + d), int(cz + sx * d)), E.OUTLINE, 5 * SS,
                 cv2.LINE_AA, shift=4)
        cv2.line(image, (int(cx - d), int(cz - sx * d)), (int(cx + d), int(cz + sx * d)), colour, 3 * SS,
                 cv2.LINE_AA, shift=4)


def dot(image: np.ndarray, state: np.ndarray, colour, heading: bool = True) -> None:
    size = image.shape[0]
    m = size / (2 * G.VIEW)
    x, z = float(state[0]), float(state[2])
    if heading:
        dx, dz = G.heading(float(state[R.YAW]))
        cv2.line(image, pt(x, z, size), pt(x + 1.8 * dx, z + 1.8 * dz, size), E.OUTLINE, 5 * SS, cv2.LINE_AA, shift=4)
        cv2.line(image, pt(x, z, size), pt(x + 1.8 * dx, z + 1.8 * dz, size), colour, 3 * SS, cv2.LINE_AA, shift=4)
    radius = int(round(E.DOT * m * 16))
    cv2.circle(image, pt(x, z, size), radius + int(1.5 * SS * 16), E.OUTLINE, -1, cv2.LINE_AA, shift=4)
    cv2.circle(image, pt(x, z, size), radius, colour, -1, cv2.LINE_AA, shift=4)


def dot_boxes(xz: list[tuple[float, float]], size: int, radius: float) -> list:
    m = size / (2 * G.VIEW)
    r = radius * m
    boxes = []
    for x, z in xz:
        px, pz = E.to_px(x, z, size)
        boxes.append((px - r, pz - r, px + r, pz + r))
    return boxes


def tag(image: np.ndarray, centre: tuple[float, float], text: str, colour, avoid: list) -> None:
    """Like ete_map_grid.draw_tag, but tries more places (further out and diagonal) before overlapping."""
    size = image.shape[0]
    scale, thick = 0.5 * SS, SS + 1
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad, gap = 3 * SS, int(round(E.DOT * size / (2 * G.VIEW))) + 3 * SS
    w, h = tw + 2 * pad, th + 2 * pad + base // 2
    cx, cy = centre
    candidates = []
    for ring in range(4):
        g = gap + ring * (h + SS)
        sides = [(cx + g, cy - h / 2), (cx - g - w, cy - h / 2), (cx - w / 2, cy - g - h), (cx - w / 2, cy + g)]
        diagonals = [(cx + g * 0.7, cy - g * 0.7 - h), (cx - g * 0.7 - w, cy - g * 0.7 - h),
                     (cx + g * 0.7, cy + g * 0.7), (cx - g * 0.7 - w, cy + g * 0.7)]
        candidates += sides + diagonals
    inside = [(x, y) for x, y in candidates if 0 <= x and x + w < size and 0 <= y and y + h < size]
    free = [(x, y) for x, y in inside
            if all(x + w <= a or x >= c or y + h <= b or y >= d for a, b, c, d in avoid)]
    x, y = (free or inside or [(min(max(cx + gap, 0), size - w - 1), min(max(cy - h / 2, 0), size - h - 1))])[0]
    x, y = int(x), int(y)
    avoid.append((x, y, x + w, y + h))
    cv2.rectangle(image, (x, y), (x + w, y + h), E.OUTLINE, -1, cv2.LINE_AA)
    cv2.rectangle(image, (x + SS, y + SS), (x + w - SS, y + h - SS), colour, -1, cv2.LINE_AA)
    cv2.putText(image, text, (x + pad, y + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                cv2.LINE_AA)


def fmt_m(value: float) -> str:
    return f"{value * 100:.0f} cm" if value < 0.995 else f"{value:.1f} m"


def clock(f: int) -> str:
    s = f / FPS
    return f"{int(s // 60)}:{s % 60:04.1f}"


def text_rows(rows: list[tuple[str, tuple, bool]], width: int, height: int, size: int = 17) -> np.ndarray:
    """Render lines of (text, rgb colour, bold) to a BGR strip (PIL text is nicer than Hershey)."""
    image = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    regular, bold = font(size), font(size, True)
    y = 0
    for text, colour, heavy in rows:
        if text:
            draw.text((0, y), text, font=bold if heavy else regular, fill=colour)
        y += size + 8
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def rgb(c: np.ndarray) -> tuple:
    return int(c[2]), int(c[1]), int(c[0])


# ---------------------------------------------------------------- motion error video
PLOT_X, PLOT_W = PANEL_X + 46, PANEL_W - 56
LOG_LO, LOG_HI = -2.0, 1.0                  # error plot: 1 cm .. 10 m


def lives(truth: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per life (start frame, first frame with error > SPLIT or inf) and life start of each [T, P] frame."""
    frames, players = truth.shape[:2]
    alive = truth[..., R.DEAD] < 0.5
    starts, firsts = [], []
    since = np.zeros((frames, players), np.int64)
    for p in range(players):
        begin = None
        for f in range(frames):
            if alive[f, p] and begin is None:
                begin = f
                starts.append(f)
                firsts.append(np.inf)
            if not alive[f, p]:
                begin = None
                continue
            since[f, p] = begin
            if error[f, p] > SPLIT and firsts[-1] == np.inf:
                firsts[-1] = f
    return np.array(starts), np.array(firsts, float), since


def error_plot(error: np.ndarray, frames: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Background (axes) and the fully drawn curves of the whole-episode error plot, [height, PANEL_W]."""
    base = np.zeros((height, PANEL_W, 3), np.uint8)
    top, bottom = 22, height - 26
    ypx = lambda v: bottom - (np.log10(np.clip(v, 10 ** LOG_LO, 10 ** LOG_HI)) - LOG_LO) / (LOG_HI - LOG_LO) * (bottom - top)
    ox = PLOT_X - PANEL_X
    cv2.putText(base, "position error over the episode (log scale, minutes)", (0, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                INK_BGR, 1, cv2.LINE_AA)
    for value, label in ((0.01, "1 cm"), (0.1, "10 cm"), (1.0, "1 m"), (10.0, "10 m")):
        y = int(round(ypx(value)))
        colour = (90, 90, 160) if value == SPLIT else (70, 70, 70)
        for x in range(ox, ox + PLOT_W, 6 if value == SPLIT else 1):
            cv2.line(base, (x, y), (min(x + (3 if value == SPLIT else 1), ox + PLOT_W), y), colour, 1)
        cv2.putText(base, label, (0, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED_BGR, 1, cv2.LINE_AA)
    minutes = frames / FPS / 60
    for minute in range(0, int(minutes) + 1, 2 if minutes > 4 else 1):
        x = ox + int(round(minute * 60 * FPS / max(frames - 1, 1) * (PLOT_W - 1)))
        cv2.line(base, (x, bottom), (x, bottom + 4), MUTED_BGR, 1)
        cv2.putText(base, f"{minute}", (x - 4, bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, MUTED_BGR, 1, cv2.LINE_AA)
    full = base.copy()
    columns = np.minimum((np.arange(frames) / max(frames - 1, 1) * (PLOT_W - 1)).astype(int), PLOT_W - 1)
    for p in range(error.shape[1]):
        peak = np.full(PLOT_W, np.nan)
        for c in range(PLOT_W):
            values = error[columns == c, p]
            values = values[np.isfinite(values)]
            if values.size:
                peak[c] = values.max()
        colour = E.COLOURS[p].tolist()
        for c in range(1, PLOT_W):
            if np.isfinite(peak[c - 1]) and np.isfinite(peak[c]):
                cv2.line(full, (ox + c - 1, int(round(ypx(peak[c - 1])))), (ox + c, int(round(ypx(peak[c])))),
                         colour, 1, cv2.LINE_AA)
    return base, full


def render_motion(job: tuple) -> tuple[str, str]:
    name, cache, out, ffmpeg = job
    try:
        data = np.load(cache)
        truth, predicted = data["truth"].astype(np.float64), data["predicted"].astype(np.float64)
        frames, players = truth.shape[:2]
        alive = (truth[..., R.DEAD] < 0.5) & (predicted[..., R.DEAD] < 0.5)
        error = np.where(alive, np.linalg.norm(predicted[..., :3] - truth[..., :3], axis=-1), np.nan)
        starts, firsts, since = lives(truth, error)
        legend = [("dot", "recorded position"), ("ring", "model's position (dashed trail)"),
                  ("link", "error; tag gives its size"), ("red_link", "error over 1 m"), ("x", "dead (real deaths)")]
        base, y = frame_base("Motion model", [], legend)
        rows_y = y + 10
        plot_y = rows_y + 6 * 25 + 14
        plot_h = H - plot_y - 8
        plot_base, plot_full = error_plot(error, frames, plot_h)
        background = cv2.resize(E.map_background(MAP * SS), (MAP * SS, MAP * SS)).astype(np.uint8)
        size = MAP * SS
        m = size / (2 * G.VIEW)
        running = []                                                   # finite errors so far, for the median
        writer = E.open_encoder(ffmpeg, out, FPS, W, H)
        for f in range(frames):
            image = background.copy()
            for p in range(players):
                lo = max(0, f - TRAIL)
                trail(image, truth[lo:f + 1, p], E.COLOURS[p], dashed=False)
                trail(image, predicted[max(lo, 0):f + 1, p], E.COLOURS[p], dashed=True)
            for p in range(players):
                if not alive[f, p]:
                    continue
                t, q = truth[f, p], predicted[f, p]
                colour = RED if error[f, p] > SPLIT else (255, 255, 255)
                cv2.line(image, pt(t[0], t[2], size), pt(q[0], q[2], size), E.OUTLINE, 4 * SS, cv2.LINE_AA, shift=4)
                cv2.line(image, pt(t[0], t[2], size), pt(q[0], q[2], size), colour, 2 * SS, cv2.LINE_AA, shift=4)
            for p in range(players):
                t = truth[f, p]
                c = E.COLOURS[p].tolist()
                if t[R.DEAD] > 0.5:
                    cross(image, t[0], t[2], c)
                    continue
                dot(image, t, c)
            for p in range(players):                                   # rings on top, so they stay visible
                q = predicted[f, p]
                if q[R.DEAD] > 0.5 or truth[f, p, R.DEAD] > 0.5:
                    continue
                r = int(round((E.DOT + 0.24) * m * 16))
                cv2.circle(image, pt(q[0], q[2], size), r, E.OUTLINE, 5 * SS, cv2.LINE_AA, shift=4)
                cv2.circle(image, pt(q[0], q[2], size), r, E.COLOURS[p].tolist(), 3 * SS, cv2.LINE_AA, shift=4)
            avoid = dot_boxes([(truth[f, p, 0], truth[f, p, 2]) for p in range(players)], size, E.DOT + 0.45)
            avoid += dot_boxes([(predicted[f, p, 0], predicted[f, p, 2]) for p in range(players)], size, E.DOT + 0.45)
            for p in range(players):
                if alive[f, p]:
                    tag(image, tuple(float(v) for v in E.to_px(truth[f, p, 0], truth[f, p, 2], size)),
                               fmt_m(error[f, p]), E.COLOURS[p].tolist(), avoid)
            frame = base.copy()
            frame[MAP_Y:MAP_Y + MAP, MAP_X:MAP_X + MAP] = cv2.resize(image, (MAP, MAP), interpolation=cv2.INTER_AREA)

            now = error[f][np.isfinite(error[f])]
            running.extend(now.tolist())
            started = int((starts <= f).sum())
            split = int((firsts <= f).sum())
            rows = [(f"t = {clock(f)}   frame {f}", (255, 255, 255), True)]
            for p in range(players):
                if truth[f, p, R.DEAD] > 0.5:
                    rows.append((f"Player {p + 1}   dead", rgb(E.COLOURS[p]), False))
                else:
                    life = (f - since[f, p]) / FPS
                    rows.append((f"Player {p + 1}   error {fmt_m(error[f, p]):>6}   alive {int(life // 60)}:"
                                 f"{life % 60:04.1f}", rgb(E.COLOURS[p]), False))
            median = float(np.median(running)) if running else 0.0
            rows.append((f"median so far {fmt_m(median)}   lives over 1 m: {split} of {started}",
                         (220, 220, 220), False))
            frame[rows_y:rows_y + 6 * 25, PANEL_X:PANEL_X + PANEL_W] = text_rows(rows, PANEL_W, 6 * 25)
            plot = plot_base.copy()
            cx = PLOT_X - PANEL_X + int(round(f / max(frames - 1, 1) * (PLOT_W - 1)))
            plot[:, :cx + 1] = plot_full[:, :cx + 1]
            cv2.line(plot, (cx, 20), (cx, plot_h - 26), (255, 255, 255), 1)
            frame[plot_y:plot_y + plot_h, PANEL_X:PANEL_X + PANEL_W] = plot
            writer.stdin.write(np.ascontiguousarray(frame).tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            return name, f"error: ffmpeg exited with {writer.returncode}"
        finite = error[np.isfinite(error)]
        return name, (f"ok {frames} frames; error median {np.median(finite):.3f} m, mean {finite.mean():.2f} m, "
                      f"lives over 1 m {int(np.isfinite(firsts).sum())}/{len(starts)}")
    except Exception as exc:                                             # noqa: BLE001
        import traceback
        return name, f"error {exc!r}\n{traceback.format_exc()}"


# ---------------------------------------------------------------- hit model video
def shots(truth: np.ndarray, actions: np.ndarray) -> list[list[tuple]]:
    """Per frame f, the real shots leaving f (fired by actions[f + 1]): (shooter, end_x, end_z, victim or -1)."""
    frames, players = truth.shape[:2]
    real = G.real_shots(truth.astype(np.float32), actions.astype(np.float32))      # real[k]: press of actions[k]
    out: list[list[tuple]] = [[] for _ in range(frames)]
    for k in range(1, frames):
        f = k - 1
        for i in np.flatnonzero(real[k]):
            s = truth[f, i]
            yaw = float((s[R.YAW] + actions[k, i, R.LOOK_YAW] + np.pi) % (2 * np.pi) - np.pi)
            pitch = float(np.clip(s[R.PITCH] + actions[k, i, R.LOOK_PITCH], -R.PITCH_LIMIT, R.PITCH_LIMIT))
            forward = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
            eye = s[:3] + np.array([0.0, R.EYE_HEIGHT, 0.0])
            best, best_along = -1, np.inf
            for j in range(players):
                v = truth[f, j]
                if j == i or v[R.DEAD] > 0.5:
                    continue
                feet = v[:3] - eye
                flat = forward[[0, 2]]
                along = float(feet[[0, 2]] @ flat / max(flat @ flat, 1e-9))
                miss = float(np.linalg.norm(feet[[0, 2]] - along * flat))
                height = along * forward[1] - feet[1]
                if along <= 0 or miss > HIT_MISS or not (0.0 <= height <= HIT_TOP):
                    continue
                n = max(int(np.hypot(*feet[[0, 2]]) / 0.05), 2)
                fx = np.linspace(s[0], v[0], n)[1:-1]
                fz = np.linspace(s[2], v[2], n)[1:-1]
                if G.in_wall(fx, fz).any():
                    continue
                if along < best_along:
                    best, best_along = j, along
            if best >= 0:
                v = truth[f, best]
                out[f].append((int(i), float(v[0]), float(v[2]), best))
            else:
                ex, ez = G.ray_end(float(s[0]), float(s[2]), yaw)
                out[f].append((int(i), ex, ez, -1))
    return out


def hazard_plot(hazard: np.ndarray, onsets: list[tuple[int, int]], f: int, height: int) -> np.ndarray:
    """The last HAZARD_SPAN frames of p(death) per player, ending at f, [height, PANEL_W]."""
    plot = np.zeros((height, PANEL_W, 3), np.uint8)
    top, bottom = 24, height - 26
    ox = PLOT_X - PANEL_X
    cv2.putText(plot, "p(death on the next frame), last 15 s", (0, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, INK_BGR, 1,
                cv2.LINE_AA)
    ypx = lambda v: int(round(bottom - np.clip(v, 0, 1) * (bottom - top)))
    for value in (0.0, 0.5, 1.0):
        cv2.line(plot, (ox, ypx(value)), (ox + PLOT_W, ypx(value)), (70, 70, 70), 1)
        cv2.putText(plot, f"{value:.1f}", (0, ypx(value) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, MUTED_BGR, 1, cv2.LINE_AA)
    for seconds in range(0, HAZARD_SPAN // FPS + 1, 5):
        x = ox + PLOT_W - 1 - int(round(seconds * FPS / (HAZARD_SPAN - 1) * (PLOT_W - 1)))
        cv2.line(plot, (x, bottom), (x, bottom + 4), MUTED_BGR, 1)
        cv2.putText(plot, "now" if seconds == 0 else f"-{seconds} s", (x - (26 if seconds == 0 else 14), bottom + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, MUTED_BGR, 1, cv2.LINE_AA)
    lo = f - HAZARD_SPAN + 1
    xpx = lambda g: ox + int(round((g - lo) / (HAZARD_SPAN - 1) * (PLOT_W - 1)))
    for g, p in onsets:                                           # real deaths: g is the first dead frame
        if lo <= g - 1 <= f:
            x = xpx(g - 1)
            colour = E.COLOURS[p].tolist()
            for y in range(top, bottom, 6):
                cv2.line(plot, (x, y), (x, min(y + 3, bottom)), colour, 1)
            cv2.drawMarker(plot, (x, top - 2), colour, cv2.MARKER_TILTED_CROSS, 9, 2, cv2.LINE_AA)
    for p in range(hazard.shape[1]):
        colour = E.COLOURS[p].tolist()
        previous = None
        for g in range(max(lo, 0), f + 1):
            v = hazard[g, p]
            if not np.isfinite(v):
                previous = None
                continue
            point = (xpx(g), ypx(v))
            if previous is not None:
                cv2.line(plot, previous, point, colour, 2, cv2.LINE_AA)
            previous = point
    return plot


def render_hit(job: tuple) -> tuple[str, str]:
    name, cache, out, ffmpeg = job
    try:
        data = np.load(cache)
        truth, actions, hazard = data["truth"].astype(np.float64), data["actions"], data["hazard"].astype(np.float64)
        frames, players = truth.shape[:2]
        dead = truth[..., R.DEAD] > 0.5
        onset = np.zeros_like(dead)
        onset[1:] = dead[1:] & ~dead[:-1]
        onsets = [(int(g), int(p)) for g, p in zip(*np.nonzero(onset))]
        fired = shots(truth, actions)
        legend = [("hit_ray", "shot on target: within 0.45 m of a body, no wall"),
                  ("ray", "shot that misses (shooter's colour)"),
                  ("halo", "p(death on the next frame); tagged from 5%"),
                  ("kill", "real death, with p given the frame before"), ("x", "dead")]
        base, y = frame_base("Hit model", [], legend)
        rows_y = y + 10
        plot_y = rows_y + 7 * 25 + 10
        plot_h = H - plot_y - 8
        background = cv2.resize(E.map_background(MAP * SS), (MAP * SS, MAP * SS)).astype(np.uint8)
        size = MAP * SS
        m = size / (2 * G.VIEW)
        expected = np.nancumsum(np.nan_to_num(hazard, nan=0.0), 0)       # expected[f]: deaths by frame f + 1
        true_count = np.cumsum(onset, 0)
        writer = E.open_encoder(ffmpeg, out, FPS, W, H)
        for f in range(frames):
            image = background.copy()
            for p in range(players):
                trail(image, truth[max(0, f - TRAIL):f + 1, p], E.COLOURS[p], dashed=False)
            recent = [(age, shot) for age in range(SHOT_FADE - 1, -1, -1) if f - age >= 0
                      for shot in fired[f - age]]                          # older shots first, fading
            for age, (shooter, ex, ez, victim) in recent:                  # misses: thin, under the players
                if victim >= 0:
                    continue
                s = truth[f - age, shooter]
                w = 1.0 - age / SHOT_FADE
                colour = (E.FLOOR * (1 - w) + E.COLOURS[shooter] * w).tolist()
                cv2.line(image, pt(s[0], s[2], size), pt(ex, ez, size), colour, SS, cv2.LINE_AA, shift=4)
            for p in range(players):
                t = truth[f, p]
                if t[R.DEAD] > 0.5:
                    cross(image, t[0], t[2], E.COLOURS[p].tolist())
                    continue
                v = hazard[f, p]
                if np.isfinite(v) and v >= 0.01:
                    r = int(round((E.DOT + 0.3 + 0.9 * np.sqrt(v)) * m * 16))
                    cv2.circle(image, pt(t[0], t[2], size), r, RED, int((1 + 3 * np.sqrt(v)) * SS), cv2.LINE_AA,
                               shift=4)
                dot(image, t, E.COLOURS[p].tolist())
            for age, (shooter, ex, ez, victim) in recent:                  # on target: tracer above the players
                if victim < 0:
                    continue
                s = truth[f - age, shooter]
                w = 1.0 - age / SHOT_FADE
                colour = (E.FLOOR * (1 - w) + np.array(TRACER) * w).tolist()
                outline = (E.FLOOR * (1 - w) + np.array(E.OUTLINE) * w).tolist()
                a, b = pt(s[0], s[2], size), pt(ex, ez, size)
                cv2.line(image, a, b, outline, 5 * SS, cv2.LINE_AA, shift=4)
                cv2.line(image, a, b, colour, 3 * SS, cv2.LINE_AA, shift=4)
                cv2.circle(image, b, int(0.22 * m * 16), outline, -1, cv2.LINE_AA, shift=4)
                cv2.circle(image, b, int(0.15 * m * 16), colour, -1, cv2.LINE_AA, shift=4)
            avoid = dot_boxes([(truth[f, p, 0], truth[f, p, 2]) for p in range(players)], size, E.DOT + 0.5)
            for p in range(players):
                t = truth[f, p]
                centre = tuple(float(v) for v in E.to_px(t[0], t[2], size))
                if t[R.DEAD] > 0.5:
                    g = f
                    while g > 0 and dead[g - 1, p]:
                        g -= 1
                    if f - g < KILL_FRAMES and g > 0 and onset[g, p]:
                        before = hazard[g - 1, p]
                        tag(image, centre, f"killed, p {before:.0%}" if np.isfinite(before) else "killed",
                                   (25, 25, 170), avoid)
                elif np.isfinite(hazard[f, p]) and hazard[f, p] >= TAG_P:
                    tag(image, centre, f"p {hazard[f, p]:.0%}", E.COLOURS[p].tolist(), avoid)
            frame = base.copy()
            frame[MAP_Y:MAP_Y + MAP, MAP_X:MAP_X + MAP] = cv2.resize(image, (MAP, MAP), interpolation=cv2.INTER_AREA)
            done = expected[f - 1] if f > 0 else np.zeros(players)             # p up to frame f-1 -> deaths by f
            rows = [(f"t = {clock(f)}   frame {f}", (255, 255, 255), True)]
            for p in range(players):
                v = hazard[f, p]
                now = "dead" if dead[f, p] else (f"p {v:6.1%}" if np.isfinite(v) else "")
                rows.append((f"Player {p + 1}   {now:>8}   deaths {true_count[f, p]:3d}, expected {done[p]:5.1f}",
                             rgb(E.COLOURS[p]), False))
            rows.append((f"all players: {int(true_count[f].sum())} deaths, expected {done.sum():.1f}",
                         (220, 220, 220), False))
            rows.append(("expected = summed p(death) so far", (150, 150, 150), False))
            frame[rows_y:rows_y + 7 * 25, PANEL_X:PANEL_X + PANEL_W] = text_rows(rows, PANEL_W, 7 * 25)
            frame[plot_y:plot_y + plot_h, PANEL_X:PANEL_X + PANEL_W] = hazard_plot(hazard, onsets, f, plot_h)
            writer.stdin.write(np.ascontiguousarray(frame).tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            return name, f"error: ffmpeg exited with {writer.returncode}"
        on_target = sum(1 for frame_shots in fired for s in frame_shots if s[3] >= 0)
        total = sum(len(s) for s in fired)
        return name, (f"ok {frames} frames; {len(onsets)} deaths, expected {np.nansum(hazard):.1f}; "
                      f"{total} real shots, {on_target} on target")
    except Exception as exc:                                             # noqa: BLE001
        import traceback
        return name, f"error {exc!r}\n{traceback.format_exc()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO / "checkpoints" / "simple_fps_paper_ablations" / "final" / "seed0" / "best.pt")
    parser.add_argument("--data-root", type=Path, default=REPO / "dataset_custom_shared_skins")
    parser.add_argument("--out", type=Path, default=Path.home() / "Desktop" / "state_model_videos")
    parser.add_argument("--only", choices=["motion", "hit"], default=None)
    parser.add_argument("--episodes", default=None, help="comma-separated indices into the test split")
    parser.add_argument("--frames", type=int, default=None, help="only the first N frames (for a quick look)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ffmpeg", default=str(Path.home() / "Desktop" / "gaussian-splatting" / "SIBR_viewers"
                                                / "extlibs" / "ffmpeg" / "bin" / "ffmpeg.exe"))
    args = parser.parse_args()

    kinds = {args.only} if args.only else {"motion", "hit"}
    data = compute(args.checkpoint, args.data_root, args.device, args.frames, kinds)
    keep = [int(i) for i in args.episodes.split(",")] if args.episodes else range(len(data))
    cache = args.out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in keep:
        d = data[i]
        path = cache / f"{i:02d}.npz"
        np.savez(path, **{k: v for k, v in d.items() if k != "name"})
        for kind in sorted(kinds):
            folder = args.out / ("motion_error" if kind == "motion" else "hit_model")
            folder.mkdir(parents=True, exist_ok=True)
            suffix = f"_first{args.frames}" if args.frames else ""
            jobs.append((kind, (d["name"], str(path), folder / f"{i + 1:02d}_{d['name']}{suffix}.mp4", args.ffmpeg)))
    print(f"{len(jobs)} videos to render", flush=True)
    started = time.time()
    with Pool(args.workers) as pool:
        results = [pool.apply_async(render_motion if kind == "motion" else render_hit, (job,)) for kind, job in jobs]
        for n, ((kind, job), result) in enumerate(zip(jobs, results), 1):
            name, status = result.get()
            print(f"[{n}/{len(jobs)}] {kind} {Path(job[2]).name}: {status} ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
