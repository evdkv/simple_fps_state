"""2x2 comparison videos for the selected clips, with the top-down map and the camera player's input.

Layout (1280x720): the videos fill the top row and the bottom left (left black when a clip has only two), and
the map with the input card is the bottom-right cell.

python simple_fps_state/scripts/selected_compare.py [--root DIR] [--workers 6] [--only GROUP]

--root (default Desktop/selected/selected) holds four groups of clip folders <clip>/frames_<a>_<b>/, each
with 512x288 panels at 20 Hz:

  shared_gt/sharedskin   world model on ground-truth states, 30 s windows      GT | ours | Solaris
  variedskin             same, varied-skin episodes                            GT | ours
  spliced_videos_ete     world model on state-model rollouts (end to end)      rendered generated states | ours
  full_video             one continuous 10-minute generation per player        GT | ours

plus --one-v-one (Desktop/selected/spliced_1v1_30s/.../sharedskin): 30 s windows of the 1v1 models, GT | ours,
with an enlarged input card and no map in the bottom-right cell (compare_actions.mp4).

"Ours" is the FOV-routed model (02_fov_routed_16d = 250k steps, or the 500k checkpoint). Where a clip holds
both, the one with the lower pixel error against the reference panel is used. Clips without a FOV-routed
panel use the model they hold (OTHERS); every model panel is labelled "Ours", and compare_manifest.json
records which file each one is. The varied-skin model only exists as
02_varied_player_field_16d, which is used there. Other players on the camera player's screen (frustum plus
wall occlusion, ete_map_grid.visibility; agrees with YOLO detections on the GT videos on 96-98% of frames)
get a "visible" tag on the map.

Frame alignment (checked by matching the clips against the dataset POV videos and the rendered references):
  30 s windows <ep>_p<id>_f<s>, clip frames_<a>_<b>: clip frame k shows episode frame s + 40 + a + k
      (end to end: rollout row 40 + a + k of rollouts/simple_fps_30s_gt_respawn, the states that drove it);
  full_video <ep>_p<id>/frames_<a>_<b>: clip frame k shows episode frame a + 40 + k.
The map shows the states the world model was conditioned on, and the input card the recorded actions of the
camera player (actions[t] takes frame t-1 to frame t). The varied-skin episodes have no recorded actions on
this machine, so their videos get the map only.

Writes compare_map_actions.mp4 (compare_map.mp4 for varied skin) into each clip folder and
compare_manifest.json into --root.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ete_map_grid as M  # noqa: E402

DESKTOP = Path.home() / "Desktop"
REPO = Path(__file__).resolve().parents[2]
SHARED_DATA = REPO / "dataset_custom_shared_skins" / "test"
VARIED_DATA = DESKTOP / "variedskin_states_20261115-20261115T212428Z-1-001" / "variedskin_states_20261115" / "test"
ETE_STATES = REPO / "rollouts" / "simple_fps_30s_gt_respawn"
FFMPEG = str(DESKTOP / "gaussian-splatting" / "SIBR_viewers" / "extlibs" / "ffmpeg" / "bin" / "ffmpeg.exe")
FPS = 20.0
W, H = M.CELL_W, M.CELL_H
OURS = ("02_fov_routed_16d", "04_fov_routed_16d_500k", "08_fov_routed_16d_500k", "09_fov_routed_16d_500k",
        "03_fov_routed_16d_1v1_500k")
VARIED_OURS = "02_varied_player_field_16d"
# used, under their own names, in clips that have no FOV-routed panel
OTHERS = {"07_dense_player_field_16d_1v1": "Dense player-field 16D (1v1)",
          "02_dense_player_field_16d_1v1": "Dense player-field 16D (1v1)",
          "03_dense_player_field_16d": "Dense player-field 16D",
          "10_player_field_16d_500k": "Player-field 16D 500k",
          "05_player_field_16d_500k": "Player-field 16D 500k",
          "04_player_field_16d_1v1_500k": "Player-field 16D 500k (1v1)"}


def clip_name(folder: Path) -> tuple[str, int, int | None]:
    """'<episode>_p<id>[_f<start>]' -> episode, player id, window start (None for full episodes)."""
    m = re.fullmatch(r"(job-\d+-\d+)_p(\d)(?:_f(\d+))?", folder.name)
    return m.group(1), int(m.group(2)), (int(m.group(3)) if m.group(3) else None)


def gray_small(path: Path, limit: int = 400) -> np.ndarray:
    reader, out = cv2.VideoCapture(str(path)), []
    while len(out) < limit:
        ok, frame = reader.read()
        if not ok:
            break
        out.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72), interpolation=cv2.INTER_AREA))
    return np.asarray(out, np.float32)


def pick_ours(clip: Path, reference: Path) -> tuple[Path | None, str, dict]:
    """The FOV-routed panel of the clip and its label; with two checkpoints, the one closer to the reference
    in pixels. Without a FOV-routed panel, the other model of the clip under its own name."""
    found = [clip / f"{name}.mp4" for name in OURS if (clip / f"{name}.mp4").exists()]
    label = "Ours"
    if not found:
        found = [clip / f"{name}.mp4" for name in OTHERS if (clip / f"{name}.mp4").exists()]
        if not found:
            return None, "", {}
    if len(found) < 2:
        return found[0], label, {}
    ref = gray_small(reference)
    errors = {}
    for path in found:
        frames = gray_small(path)
        n = min(len(ref), len(frames))
        errors[path.name] = float(np.mean((frames[:n] - ref[:n]) ** 2))
    best = min(found, key=lambda p: errors[p.name])
    return best, label, errors


def collect(root: Path, one_v_one: Path, only: str | None) -> tuple[list[dict], list[str]]:
    jobs, skipped = [], []

    def add(group, clip, panels, states, row0, actions, frame0, t0, cell_label, errors):
        jobs.append(dict(group=group, clip=str(clip), panels=[(str(p), l) for p, l in panels], states=str(states),
                         row0=row0, camera=player - 1, actions=str(actions) if actions else None, frame0=frame0,
                         t0=t0, cell_label=cell_label, choice_errors=errors, map=group != "1v1",
                         out=str(clip / ("compare_actions.mp4" if group == "1v1" else
                                         "compare_map_actions.mp4" if actions else "compare_map.mp4"))))

    for group, base in (("shared", root / "shared_gt" / "sharedskin"), ("varied", root / "variedskin"),
                        ("ete", root / "spliced_videos_ete"), ("full", root / "full_video"), ("1v1", one_v_one)):
        if only and group != only:
            continue
        for clip in sorted(base.glob("*/frames_*")):
            episode, player, start = clip_name(clip.parent)
            a = int(clip.name.split("_")[1])
            if group == "varied":
                ours, label, errors = clip / f"{VARIED_OURS}.mp4", "Ours", {}
            else:
                reference = clip / ("01_rendered_state_reference.mp4" if group == "ete" else "01_ground_truth.mp4")
                ours, label, errors = pick_ours(clip, reference)
            if ours is None or not ours.exists():
                skipped.append(f"{group}/{clip.parent.name}/{clip.name}")
                continue
            if group in ("shared", "1v1"):
                panels = [(clip / "01_ground_truth.mp4", "Ground truth"), (ours, label)]
                if (clip / "08_solaris_causal_s50.mp4").exists():
                    panels.append((clip / "08_solaris_causal_s50.mp4", "Solaris"))
                add(group, clip, panels, SHARED_DATA / episode / "states.npz", start + 40 + a,
                    SHARED_DATA / episode / "actions.npz", start + 40 + a, a / FPS, "Ground-truth state", errors)
            elif group == "varied":
                panels = [(clip / "01_ground_truth.mp4", "Ground truth"), (ours, label)]
                add(group, clip, panels, VARIED_DATA / episode / "states.npz", start + 40 + a, None,
                    start + 40 + a, a / FPS, "Ground-truth state", errors)
            elif group == "ete":
                rollouts = json.loads((ETE_STATES / "manifest.json").read_text())["rollouts"]
                path = next(r["path"] for r in rollouts
                            if (r["episode"], r["player"], r["start_frame"]) == (episode, player, start))
                states = ETE_STATES / path / "states.npz"
                panels = [(clip / "01_rendered_state_reference.mp4", "Rendered generated states"), (ours, label)]
                add(group, clip, panels, states, 40 + a, SHARED_DATA / episode / "actions.npz", start + 40 + a,
                    a / FPS, "Generated state", errors)
            else:
                panels = [(clip / "01_ground_truth.mp4", "Ground truth"), (ours, label)]
                add(group, clip, panels, SHARED_DATA / episode / "states.npz", a + 40,
                    SHARED_DATA / episode / "actions.npz", a + 40, a / FPS, "Ground-truth state", errors)
    return jobs, skipped


INPUT_SCALE = 2.0                       # the input card in the 1v1 videos (no map), relative to the map videos


def inputs_cell(font, small) -> tuple[np.ndarray, tuple[int, int]]:
    """Cell for the videos without a map: a label and the space for an enlarged input card (top-left corner)."""
    cell = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(cell)
    label = "Camera player's input"
    box = draw.textbbox((0, 0), label, font=font)
    draw.rectangle((6, 6, 6 + box[2] + 12, 6 + 30), fill=(58, 58, 58))
    draw.text((12, 6 + (30 - box[3]) // 2 - 1), label, font=font, fill=(255, 255, 255))
    card_w, card_h = int(round(M.KEYS_W * INPUT_SCALE)), int(round(M.KEYS_H * INPUT_SCALE))
    corner = ((W - card_w) // 2, (H - card_h) // 2 + 4)
    note = "keys: filled while held    look: change in view this frame"
    width = draw.textlength(note, font=small)
    draw.text(((W - width) / 2, corner[1] + card_h + 14), note, font=small, fill=(170, 170, 170))
    return cv2.cvtColor(np.array(cell), cv2.COLOR_RGB2BGR), corner


def label_patch(text: str, font) -> np.ndarray:
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    box = probe.textbbox((0, 0), text, font=font)
    image = Image.new("RGB", (box[2] + 12, 30), (58, 58, 58))
    ImageDraw.Draw(image).text((6, (30 - box[3]) // 2 - 1), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def clock(seconds: float) -> str:
    return f"t = {int(seconds // 60)}:{seconds % 60:04.1f}"


def process(job: dict) -> tuple[str, str]:
    name = f"{job['group']}/{Path(job['clip']).parent.name}/{Path(job['clip']).name}"
    try:
        font = ImageFont.truetype(M.FONT_PATH, 22)
        actions = job["actions"]
        small = ImageFont.truetype(M.FONT_PATH, 16 if actions else 17)
        camera = job["camera"]
        with_map = job.get("map", True)
        readers = [cv2.VideoCapture(p) for p, _ in job["panels"]]
        frames = min(int(r.get(cv2.CAP_PROP_FRAME_COUNT)) for r in readers)
        if with_map:
            cell = M.static_cell(camera, font, small, actions=bool(actions), label=job["cell_label"])
            all_states = np.load(job["states"])["states"].astype(np.float64)
            lo = max(0, job["row0"] - M.TRAIL)
            hi = min(len(all_states), job["row0"] + frames)
            states = all_states[lo:hi]                                 # only the rows the clip needs
            ends = M.view_ends(states, camera)
            seen = M.visibility(states, camera)
            background = M.map_background(M.MAP * M.SS).astype(np.uint8)
            bold, tiny = ImageFont.truetype(M.BOLD_FONT_PATH, 17), ImageFont.truetype(M.FONT_PATH, 13)
        else:
            cell, corner = inputs_cell(font, small)
            bold = ImageFont.truetype(M.BOLD_FONT_PATH, int(round(17 * INPUT_SCALE)))
            tiny = ImageFont.truetype(M.FONT_PATH, int(round(13 * INPUT_SCALE)))
        if actions:
            data = np.load(actions)
            keys, look = data["keys"][camera], data["look"][camera]
        labels = [label_patch(text, font) for _, text in job["panels"]]
        # 2x2 grid: videos fill the top row and bottom left (black if there are only two), map bottom right
        writer = M.open_encoder(FFMPEG, Path(job["out"]), FPS, 2 * W, 2 * H)
        canvas = np.zeros((2 * H, 2 * W, 3), np.uint8)
        for k in range(frames):
            for i, reader in enumerate(readers):
                ok, frame = reader.read()
                if not ok:
                    raise RuntimeError(f"short read in panel {i} at frame {k}")
                tile = cv2.resize(frame, (W, H), interpolation=cv2.INTER_CUBIC)
                patch = labels[i]
                tile[6:6 + patch.shape[0], 6:6 + patch.shape[1]] = patch
                r, c = divmod(i, 2)
                canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = tile
            panel = cell.copy()
            if not with_map:
                card = M.draw_inputs(keys[job["frame0"] + k], look[job["frame0"] + k], bold, tiny, INPUT_SCALE)
                x, y = corner
                panel[y:y + card.shape[0], x:x + card.shape[1]] = card
            if with_map:
                row = min(job["row0"] + k, hi - 1) - lo
                panel[M.MAP_Y:M.MAP_Y + M.MAP, M.MAP_X:M.MAP_X + M.MAP] = cv2.resize(
                    M.draw_map(background, states, row, camera, ends, seen[row]), (M.MAP, M.MAP),
                    interpolation=cv2.INTER_AREA)
            if actions and with_map:
                t = job["frame0"] + k
                panel[M.KEYS_Y:M.KEYS_Y + M.KEYS_H, M.KEYS_X:M.KEYS_X + M.KEYS_W] = M.draw_inputs(
                    keys[t], look[t], bold, tiny)
            cv2.putText(panel, clock(job["t0"] + k / FPS), (12, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (235, 235, 235), 1, cv2.LINE_AA)
            canvas[H:, W:] = panel
            writer.stdin.write(canvas.tobytes())
        for reader in readers:
            reader.release()
        writer.stdin.close()
        if writer.wait() != 0:
            return name, f"error: ffmpeg exited with {writer.returncode}"
        return name, f"ok {frames} frames"
    except Exception as error:                                          # noqa: BLE001
        return name, f"error {error!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DESKTOP / "selected" / "selected_with_maps")
    parser.add_argument("--one-v-one", type=Path,
                        default=DESKTOP / "selected" / "spliced_1v1_30s" / "spliced_1v1_30s" / "sharedskin")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", choices=("shared", "varied", "ete", "full", "1v1"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    jobs, skipped = collect(args.root, args.one_v_one, args.only)
    jobs = jobs[:args.limit] if args.limit else jobs
    manifest = [{k: v for k, v in job.items() if k != "out"} | {"out": Path(job["out"]).name} for job in jobs]
    if not args.only and not args.limit:
        (args.root / "compare_manifest.json").write_text(json.dumps({"videos": manifest, "skipped": skipped},
                                                                    indent=1))
    print(f"{len(jobs)} videos; skipped (no model panel): {skipped}", flush=True)
    started = time.time()
    with Pool(args.workers) as pool:
        for n, (name, status) in enumerate(pool.imap_unordered(process, jobs), 1):
            print(f"[{n}/{len(jobs)}] {name}: {status} ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
