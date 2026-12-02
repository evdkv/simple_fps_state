"""Fill the empty cell of the end-to-end comparison grids with a top-down map of the state rollout.

python simple_fps_state/scripts/ete_map_grid.py [--videos DIR] [--states DIR] [--workers 6] [--limit N]

Each folder <episode>_p<id>_f<start> in --videos holds comparison_grid.mp4 (1280x720, 2x2, 600 frames at
20 Hz) whose bottom-right cell is black. The state-model rollout that drove the videos is
--states/test/<episode>/player_<id>/window_<kk>/states.npz (default rollouts/simple_fps_30s_gt_respawn) (640 rows: 40 ground-truth context frames, then
600 generated frames). Video frame k shows state row 40 + k (respawn teleports in the states coincide with
the hard cuts of the rendered-state video at that offset).

Writes comparison_grid_map.mp4 next to each comparison_grid.mp4 (the original is not modified). The map is
drawn as seen from above with +x right and +z down, so it has the same handedness as the first-person view.
The camera player's field of view (107 deg horizontal) is shaded up to the walls; every player has a 2 s
trail, a heading line, and an x while dead.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simple_fps_state import rules as R  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state_figures as G  # noqa: E402

DESKTOP = Path.home() / "Desktop"
REPO = Path(__file__).resolve().parents[2]
CONTEXT = 40
HFOV = 107.0
CELL_W, CELL_H = 640, 360
MAP = 340                       # map side in pixels
MAP_X, MAP_Y = CELL_W - MAP - 10, (CELL_H - MAP) // 2
SS = 2                          # supersampling for the map drawing
TRAIL = 40                      # frames (2 s)
FONT_PATH = "C:/Windows/Fonts/consola.ttf"
BOLD_FONT_PATH = "C:/Windows/Fonts/arialbd.ttf"


def bgr(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


COLOURS = [bgr(c) for c in G.PLAYER_COLOURS]
FLOOR, WALL = bgr(G.FLOOR), bgr(G.WALL)


def to_px(x, z, size: int):
    """World (x, z) to map pixels; +z points down the page."""
    s = size / (2 * G.VIEW)
    return (np.asarray(x) + G.VIEW) * s, (np.asarray(z) + G.VIEW) * s


def map_background(size: int) -> np.ndarray:
    image = np.empty((size, size, 3), np.float32)
    image[:] = WALL
    ys, xs = np.mgrid[0:size, 0:size]
    s = size / (2 * G.VIEW)
    x, z = (xs + 0.5) / s - G.VIEW, (ys + 0.5) / s - G.VIEW
    image[~G.in_wall(x, z)] = FLOOR
    return image


def view_ends(states: np.ndarray, camera: int, rays: int = 41, limit: float = 25.0, step: float = 0.05):
    """For every row, where each field-of-view ray first enters a wall: [T, rays, 2]."""
    x, z, yaw = states[:, camera, 0], states[:, camera, 2], states[:, camera, R.YAW]
    angles = yaw[:, None] + np.radians(np.linspace(-HFOV / 2, HFOV / 2, rays))[None]
    distance = np.arange(step, limit, step)
    px = x[:, None, None] - np.sin(angles)[..., None] * distance
    pz = z[:, None, None] - np.cos(angles)[..., None] * distance
    hit = G.in_wall(px, pz)
    first = np.where(hit.any(-1), hit.argmax(-1), len(distance) - 1)
    pick = lambda a: np.take_along_axis(a, first[..., None], -1)[..., 0]
    return np.stack([pick(px), pick(pz)], -1)


VFOV = 75.0                      # Godot's default vertical fov; 107 deg horizontal at 16:9
EYE = 1.5                        # camera height above the feet (m)
BODY_HEIGHTS = (0.2, 0.9, 1.6)   # sample heights on a player's body (m above the feet)
BODY_SIDE = 0.3                  # sample offsets to either side of the body axis (m)


def visibility(states: np.ndarray, camera: int, chunk: int = 512, step: float = 0.05) -> np.ndarray:
    """[T, 4] bool: whether each other living player is on the camera player's screen and not behind a wall.

    A player counts as visible when any of 9 points on its body (3 heights x centre and both sides) projects
    inside the view frustum and the straight line from the eye to that point does not cross a wall (walls
    are full height). The weapon model and other players are not treated as occluders.
    """
    out = np.zeros(states.shape[:2], bool)
    tan_h = np.tan(np.radians(VFOV / 2)) * 16 / 9
    tan_v = np.tan(np.radians(VFOV / 2))
    for lo in range(0, len(states), chunk):
        s = states[lo:lo + chunk]
        me = s[:, camera]
        yaw, pitch = me[:, R.YAW], me[:, R.PITCH]
        eye = np.stack([me[:, 0], me[:, 1] + EYE, me[:, 2]], -1)                         # [t, 3]
        fwd = np.stack([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], -1)
        right = np.stack([np.cos(yaw), np.zeros_like(yaw), -np.sin(yaw)], -1)
        up = np.cross(right, fwd)
        for p in range(states.shape[1]):
            if p == camera:
                continue
            other = s[:, p]
            dx, dz = other[:, 0] - eye[:, 0], other[:, 2] - eye[:, 2]
            norm = np.maximum(np.hypot(dx, dz), 1e-6)
            side = np.stack([-dz / norm, dz * 0, dx / norm], -1)                          # horizontal, across
            points = np.stack([other[:, :3] + np.array([0.0, h, 0.0]) + o * side
                               for h in BODY_HEIGHTS for o in (-BODY_SIDE, 0.0, BODY_SIDE)], 1)  # [t, 9, 3]
            d = points - eye[:, None]
            cz = np.einsum("tkc,tc->tk", d, fwd)
            cx = np.einsum("tkc,tc->tk", d, right)
            cy = np.einsum("tkc,tc->tk", d, up)
            on_screen = (cz > 0.05) & (np.abs(cx) < tan_h * cz) & (np.abs(cy) < tan_v * cz)
            length = np.hypot(d[..., 0], d[..., 2])                                     # [t, 9]
            n = int(np.ceil(length.max() / step)) + 1 if length.size else 1
            f = np.linspace(0.0, 1.0, n)[None, None, :]
            # stop the ray just short of the body so a player hugging a wall is not hidden by that wall
            reach = np.clip(1.0 - 0.25 / np.maximum(length, 1e-6), 0.0, 1.0)[..., None]
            px = eye[:, None, None, 0] + d[..., 0:1] * f * reach
            pz = eye[:, None, None, 2] + d[..., 2:3] * f * reach
            clear = ~G.in_wall(px, pz).any(-1)
            out[lo:lo + chunk, p] = ((on_screen & clear).any(-1)) & (other[:, R.DEAD] < 0.5) & (me[:, R.DEAD] < 0.5)
    return out


def static_cell(camera: int, font, small, actions: bool = False, label: str = "State rollout") -> np.ndarray:
    """The cell without the moving parts: label, legend and the empty map."""
    cell = Image.new("RGB", (CELL_W, CELL_H), (0, 0, 0))
    draw = ImageDraw.Draw(cell)
    box = draw.textbbox((0, 0), label, font=font)
    draw.rectangle((6, 6, 6 + box[2] + 12, 6 + 30), fill=(58, 58, 58))
    draw.text((12, 6 + (30 - box[3]) // 2 - 1), label, font=font, fill=(255, 255, 255))
    y, step = (46, 22) if actions else (60, 26)
    for p in range(4):
        b, g, r = COLOURS[p]
        rad = 7 if p == camera else 5
        draw.ellipse((18 - rad, y + 9 - rad, 18 + rad, y + 9 + rad), fill=(int(r), int(g), int(b)),
                     outline=(255, 255, 255) if p == camera else None, width=2)
        draw.text((34, y), f"Player {p + 1}" + (" (camera)" if p == camera else ""), font=small,
                  fill=(235, 235, 235))
        y += step
    y += 6
    notes = (("shaded: camera view, x: dead", "visible: on camera's screen", "keys, look: camera's input")
             if actions else
             ("shaded: camera field of view", "visible: on camera's screen", "line: heading", "trail: last 2 s",
              "x: dead"))
    if actions:
        y = KEYS_Y + KEYS_H + 10
    for text in notes:
        draw.text((12, y), text, font=small, fill=(170, 170, 170))
        y += 22
    out = cv2.cvtColor(np.array(cell), cv2.COLOR_RGB2BGR)
    out[MAP_Y:MAP_Y + MAP, MAP_X:MAP_X + MAP] = cv2.resize(map_background(MAP * SS), (MAP, MAP),
                                                           interpolation=cv2.INTER_AREA).astype(np.uint8)
    return out


DOT, CAMERA_DOT = 0.38, 0.44     # drawn player radii (m)
OUTLINE = (30, 30, 30)


def draw_tag(image: np.ndarray, centre: tuple[float, float], text: str, colour, avoid: list) -> None:
    """A label box next to a player dot (centre in pixels of the supersampled map).

    Tries right, left, above and below the dot and takes the first place inside the map that overlaps no box
    in `avoid` (placed tags and player dots, as (x0, y0, x1, y1)); the chosen box is appended to it.
    """
    size = image.shape[0]
    scale, thick = 0.5 * SS, SS + 1
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad, gap = 3 * SS, int(round(DOT * size / (2 * G.VIEW))) + 3 * SS
    w, h = tw + 2 * pad, th + 2 * pad + base // 2
    cx, cy = centre
    candidates = [(cx + gap, cy - h / 2), (cx - gap - w, cy - h / 2), (cx - w / 2, cy - gap - h),
                  (cx - w / 2, cy + gap)]
    candidates += [(x, y + dy) for dy in (h + SS, -(h + SS), 2 * (h + SS), -2 * (h + SS)) for x, y in candidates[:2]]
    inside = [(x, y) for x, y in candidates if 0 <= x and x + w < size and 0 <= y and y + h < size]
    free = [(x, y) for x, y in inside
            if all(x + w <= a or x >= c or y + h <= b or y >= d for a, b, c, d in avoid)]
    x, y = (free or inside or [(min(max(cx + gap, 0), size - w - 1), min(max(cy - h / 2, 0), size - h - 1))])[0]
    x, y = int(x), int(y)
    avoid.append((x, y, x + w, y + h))
    cv2.rectangle(image, (x, y), (x + w, y + h), OUTLINE, -1, cv2.LINE_AA)
    cv2.rectangle(image, (x + SS, y + SS), (x + w - SS, y + h - SS), colour, -1, cv2.LINE_AA)
    cv2.putText(image, text, (x + pad, y + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                cv2.LINE_AA)


def draw_map(background: np.ndarray, states: np.ndarray, row: int, camera: int, ends: np.ndarray,
             visible: np.ndarray | None = None) -> np.ndarray:
    """visible: [4] bool for this row; those players get a 'visible' tag."""
    size = background.shape[0]
    image = background.copy()
    m = size / (2 * G.VIEW)
    pt = lambda x, z: tuple(int(round(v * 16)) for v in to_px(x, z, size))   # 4 fractional bits
    frame = states[row]
    me = frame[camera]
    if me[R.DEAD] < 0.5:
        polygon = [pt(me[0], me[2])] + [pt(ex, ez) for ex, ez in ends[row]]
        overlay = image.copy()
        cv2.fillPoly(overlay, [np.array(polygon, np.int32)], COLOURS[camera].tolist(), cv2.LINE_AA, shift=4)
        image = cv2.addWeighted(overlay, 0.22, image, 0.78, 0)
    for p in range(4):                                                   # trails, cut at death and teleports
        lo = max(0, row - TRAIL)
        seg = states[lo:row + 1, p]
        alive = seg[:, R.DEAD] < 0.5
        if not alive[-1]:
            continue
        start = np.flatnonzero(~alive).max() + 1 if (~alive).any() else 0
        for k in range(start + 1, len(seg)):
            a, b = seg[k - 1], seg[k]
            if np.hypot(b[0] - a[0], b[2] - a[2]) > 1.0:
                continue
            w = 0.15 + 0.75 * k / len(seg)
            colour = (FLOOR * (1 - w) + COLOURS[p] * w).tolist()
            cv2.line(image, pt(a[0], a[2]), pt(b[0], b[2]), colour, 2 * SS, cv2.LINE_AA, shift=4)
    order = [p for p in range(4) if p != camera] + [camera]               # camera player on top
    for p in order:
        x, z = float(frame[p, 0]), float(frame[p, 2])
        c = COLOURS[p].tolist()
        if frame[p, R.DEAD] > 0.5:
            d = 0.35 * m * 16
            cx, cz = pt(x, z)
            cv2.line(image, (int(cx - d), int(cz - d)), (int(cx + d), int(cz + d)), c, 3 * SS, cv2.LINE_AA, shift=4)
            cv2.line(image, (int(cx - d), int(cz + d)), (int(cx + d), int(cz - d)), c, 3 * SS, cv2.LINE_AA, shift=4)
            continue
        dx, dz = G.heading(float(frame[p, R.YAW]))
        cv2.line(image, pt(x, z), pt(x + 1.8 * dx, z + 1.8 * dz), OUTLINE, 5 * SS, cv2.LINE_AA, shift=4)
        cv2.line(image, pt(x, z), pt(x + 1.8 * dx, z + 1.8 * dz), c, 3 * SS, cv2.LINE_AA, shift=4)
        radius = int(round((CAMERA_DOT if p == camera else DOT) * m * 16))
        if p == camera:
            cv2.circle(image, pt(x, z), radius + 3 * SS * 16, OUTLINE, -1, cv2.LINE_AA, shift=4)
            cv2.circle(image, pt(x, z), radius + 2 * SS * 16, (255, 255, 255), -1, cv2.LINE_AA, shift=4)
        else:
            cv2.circle(image, pt(x, z), radius + int(1.5 * SS * 16), OUTLINE, -1, cv2.LINE_AA, shift=4)
        cv2.circle(image, pt(x, z), radius, c, -1, cv2.LINE_AA, shift=4)
    if visible is not None:
        r = (CAMERA_DOT + 0.15) * m
        avoid = []
        for p in range(4):                                               # keep tags off the dots
            px, pz = to_px(frame[p, 0], frame[p, 2], size)
            avoid.append((px - r, pz - r, px + r, pz + r))
        for p in range(4):
            if p != camera and visible[p] and frame[p, R.DEAD] < 0.5:
                draw_tag(image, tuple(float(v) for v in to_px(frame[p, 0], frame[p, 2], size)), "visible",
                         COLOURS[p].tolist(), avoid)
    return image


KEYS_X, KEYS_Y, KEYS_W, KEYS_H = 8, 144, 274, 104       # the input card, in cell pixels
KEY, KEY_GAP = 36, 5
LOOK_SCALE = (0.12, 0.08)                             # largest |look yaw|, |look pitch| per frame (rad)
CARD, KEY_UP, KEY_EDGE, INK = (243, 243, 243), (255, 255, 255), (110, 110, 110), (30, 30, 30)


def draw_inputs(keys: np.ndarray, look: np.ndarray, bold, tiny, scale: float = 1.0) -> np.ndarray:
    """The camera player's input on one frame: WASD, fire, jump (filled when pressed) and the look change.

    keys: forward, back, right, left (analog in [0, 1]: the fraction of the 3 physics ticks the key was held),
    fire, jump (0 or 1/3: one press within the 3 ticks). Movement keys are filled in proportion to their
    value; fire and jump are filled when pressed at all. look: (yaw, pitch) change in radians. Yaw grows to
    the left (Godot), so the dot is drawn at -yaw to move right when the player turns right; pitch up is up.
    scale enlarges the card (pass fonts scaled to match); the card is (KEYS_W, KEYS_H) x scale.
    """
    u = lambda v: int(round(v * scale))
    card_w, card_h, size, gap = u(KEYS_W), u(KEYS_H), u(KEY), u(KEY_GAP)
    card = Image.new("RGB", (card_w, card_h), (0, 0, 0))
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((0, 0, card_w - 1, card_h - 1), radius=u(10), fill=CARD, outline=(138, 138, 138),
                           width=max(1, u(1)))
    x0, y0 = u(10), (card_h - 2 * size - gap) // 2

    def key(box, text, amount):
        amount = float(np.clip(amount, 0.0, 1.0))
        fill = tuple(int(round(a + (i - a) * amount)) for a, i in zip(KEY_UP, INK))
        down = amount > 0.5
        draw.rounded_rectangle(box, radius=u(6), fill=fill, outline=INK if down else KEY_EDGE, width=u(2))
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        draw.text((cx, cy), text, font=bold, fill=KEY_UP if down else INK, anchor="mm")

    for letter, col, row, index in (("W", 1, 0, R.FORWARD), ("A", 0, 1, R.LEFT), ("S", 1, 1, R.BACK),
                                    ("D", 2, 1, R.RIGHT)):
        kx, ky = x0 + col * (size + gap), y0 + row * (size + gap)
        key((kx, ky, kx + size, ky + size), letter, keys[index])
    wx = x0 + 3 * (size + gap) + u(2)
    key((wx, y0, wx + u(64), y0 + size), "Fire", float(keys[R.FIRE] > 0))
    key((wx, y0 + size + gap, wx + u(64), y0 + 2 * size + gap), "Jump", float(keys[R.JUMP] > 0))
    lx = wx + u(72)
    side = card_w - lx - u(10)                                          # look pad
    pad = (lx, y0, lx + side, y0 + 2 * size + gap - u(14))
    draw.rounded_rectangle(pad, radius=u(6), fill=KEY_UP, outline=KEY_EDGE, width=u(2))
    cx, cy = (pad[0] + pad[2]) / 2, (pad[1] + pad[3]) / 2
    rx, ry = (pad[2] - pad[0]) / 2 - u(6), (pad[3] - pad[1]) / 2 - u(6)
    draw.line((pad[0] + u(4), cy, pad[2] - u(4), cy), fill=(215, 215, 215), width=max(1, u(1)))
    draw.line((cx, pad[1] + u(4), cx, pad[3] - u(4)), fill=(215, 215, 215), width=max(1, u(1)))
    dx = float(np.clip(-look[0] / LOOK_SCALE[0], -1, 1)) * rx
    dy = float(np.clip(-look[1] / LOOK_SCALE[1], -1, 1)) * ry
    r = u(4)
    draw.line((cx, cy, cx + dx, cy + dy), fill=INK, width=u(2))
    draw.ellipse((cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r), fill=INK)
    draw.text((cx, pad[3] + u(8)), "look", font=tiny, fill=INK, anchor="mm")
    return cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)


def open_encoder(ffmpeg: str, out: Path, fps: float, width: int, height: int) -> subprocess.Popen:
    """H.264 (libx264, CRF 20, yuv420p) from raw BGR frames on stdin."""
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
               "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", str(out)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def process(job: tuple) -> tuple[str, str]:
    folder, states_path, camera, ffmpeg = Path(job[0]), Path(job[1]), job[2], job[3]
    actions_path, start = job[4], job[5]                             # actions_path None: map only
    out = folder / ("comparison_grid_map_actions.mp4" if actions_path else "comparison_grid_map.mp4")
    try:
        states = np.load(states_path)["states"].astype(np.float64)
        font = ImageFont.truetype(FONT_PATH, 22)
        small = ImageFont.truetype(FONT_PATH, 16 if actions_path else 17)
        cell = static_cell(camera, font, small, actions=bool(actions_path))
        if actions_path:
            action_file = np.load(actions_path)
            keys, look = action_file["keys"][camera], action_file["look"][camera]       # [T, 6], [T, 2]
            bold, tiny = ImageFont.truetype(BOLD_FONT_PATH, 17), ImageFont.truetype(FONT_PATH, 13)
        background = cv2.resize(map_background(MAP * SS), (MAP * SS, MAP * SS)).astype(np.uint8)
        ends = view_ends(states, camera)
        seen = visibility(states, camera)
        reader = cv2.VideoCapture(str(folder / "comparison_grid.mp4"))
        fps = reader.get(cv2.CAP_PROP_FPS) or 20.0
        writer = open_encoder(ffmpeg, out, fps, 2 * CELL_W, 2 * CELL_H)
        k = 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            row = min(CONTEXT + k, len(states) - 1)
            panel = cell.copy()
            small_map = cv2.resize(draw_map(background, states, row, camera, ends, seen[row]), (MAP, MAP),
                                   interpolation=cv2.INTER_AREA)
            panel[MAP_Y:MAP_Y + MAP, MAP_X:MAP_X + MAP] = small_map
            if actions_path:
                t = start + row                                  # episode frame shown; actions[t] led to it
                panel[KEYS_Y:KEYS_Y + KEYS_H, KEYS_X:KEYS_X + KEYS_W] = draw_inputs(keys[t], look[t], bold, tiny)
            cv2.putText(panel, f"t = {k / fps:4.1f} s", (12, CELL_H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (235, 235, 235), 1, cv2.LINE_AA)
            frame[CELL_H:, CELL_W:] = panel
            writer.stdin.write(np.ascontiguousarray(frame).tobytes())
            k += 1
        reader.release()
        writer.stdin.close()
        if writer.wait() != 0:
            return folder.name, f"error: ffmpeg exited with {writer.returncode}"
        return folder.name, f"ok {k} frames"
    except Exception as error:                                          # noqa: BLE001
        return folder.name, f"error {error!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, default=DESKTOP / "ete_videos" / "ete_videos" / "stitched_30s_with_map_inset")
    # the rollouts that drove these videos: sampled deaths with real spawn points for deaths that match a real
    # one (checked against the rendered-state videos; the plain simple_fps_30s set does not match them)
    parser.add_argument("--states", type=Path, default=REPO / "rollouts" / "simple_fps_30s_gt_respawn")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--actions", action="store_true",
                        help="also draw the camera player's keys and look input; writes comparison_grid_map_actions.mp4")
    parser.add_argument("--dataset", type=Path, default=REPO / "dataset_custom_shared_skins" / "test",
                        help="episodes with the recorded actions.npz")
    parser.add_argument("--ffmpeg", default=str(DESKTOP / "gaussian-splatting" / "SIBR_viewers" / "extlibs" / "ffmpeg"
                                                 / "bin" / "ffmpeg.exe"), help="ffmpeg with libx264")
    args = parser.parse_args()

    manifest = json.loads((args.states / "manifest.json").read_text())
    by_key = {f"{r['episode']}_p{r['player']}_f{r['start_frame']}": r for r in manifest["rollouts"]}
    jobs, missing = [], []
    for folder in sorted(p for p in args.videos.iterdir() if p.is_dir()):
        r = by_key.get(folder.name)
        if r is None or not (folder / "comparison_grid.mp4").exists():
            missing.append(folder.name)
            continue
        name = "comparison_grid_map_actions.mp4" if args.actions else "comparison_grid_map.mp4"
        if args.skip_existing and (folder / name).exists():
            continue
        actions = str(args.dataset / r["episode"] / "actions.npz") if args.actions else None
        jobs.append((str(folder), str(args.states / r["path"] / "states.npz"), r["player"] - 1, args.ffmpeg,
                     actions, r["start_frame"]))
    jobs = jobs[:args.limit] if args.limit else jobs
    print(f"{len(jobs)} videos to do; {len(missing)} folders without a rollout or grid: {missing}", flush=True)
    started = time.time()
    with Pool(args.workers) as pool:
        for n, (name, status) in enumerate(pool.imap_unordered(process, jobs), 1):
            print(f"[{n}/{len(jobs)}] {name}: {status} ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
