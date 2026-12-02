"""Write free-running state rollouts for the video world-model evaluation protocol.

Protocol (30 s rollouts): every test episode, every POV, 20 tail-aligned windows at 600-frame
intervals over the first 12000 frames. Each window has 40 ground-truth context frames followed by
600 generated frames; window k starts at frame 600 k (k = 0..18) and the last window is aligned to
the episode tail (start 11360, generates 11400..11999), so the final two windows overlap by 40
generated frames. 12 episodes x 4 POVs x 20 windows = 960 rollouts, each sampled once.

The state model is conditioned on the recorded actions of all four players. Deaths and spawn points
are sampled by the model (mode="sample"); each POV gets its own independent sample.

Output mirrors the dataset layout and file format:

    <out>/test/<episode-id>/player_<id>/window_<kk>/states.npz
        states  float32 [640, 4, 13]   frames start..start+639 (first 40 are ground truth)
        ticks   int64   [640]          the dataset ticks of those frames (frame = tick / 3)
        players int64   [4]
        slots   int64   [4]
    <out>/manifest.json                protocol, checkpoint, and one entry per rollout

python simple_fps_state/scripts/generate_rollouts.py \
    --checkpoint checkpoints/simple_fps_paper_ablations/final/seed0/best.pt --out rollouts/simple_fps_30s
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simple_fps_state import rules as R
from simple_fps_state.losses import rollout
from simple_fps_state.training import load_checkpoint


def window_starts(frames: int, context: int, horizon: int, interval: int, count: int) -> list[int]:
    starts = [k * interval for k in range(count - 1)] + [frames - context - horizon]
    if starts[-1] < starts[-2] or starts[-1] < 0:
        raise ValueError(f"{count} windows do not fit {frames} frames")
    return starts


def gt_spawn_lookup(states: torch.Tensor, match_frames: int) -> torch.Tensor:
    """[T, P] long: the ground-truth spawn index of the real death starting within +-match_frames of
    frame t (the frame a death onset is predicted on), or -1 when there is no real death nearby."""
    dead = states[..., R.DEAD] > 0.5
    frames, players = dead.shape
    lookup = torch.full((frames, players), -1, dtype=torch.long)
    for p in range(players):
        onsets = torch.nonzero(~dead[:-1, p] & dead[1:, p]).flatten() + 1
        for onset in onsets.tolist():
            alive_after = torch.nonzero(~dead[onset:, p]).flatten()
            if len(alive_after) == 0:
                continue                                   # still dead at the episode end
            spawn = int(R.nearest_spawn(states[onset + int(alive_after[0]), p, R.POS]))
            lookup[max(onset - match_frames, 0):onset + match_frames + 1, p] = spawn
    return lookup


def rollout_gt_respawn(model, window, actions, future_actions, first_frame, lookup, generator):
    """Free-running rollout (model samples deaths) where a respawn after a death that matches a real
    one takes the real spawn point; unmatched deaths sample one as usual. first_frame [B] is the
    absolute frame of window[:, -1], lookup [B, T, P] from gt_spawn_lookup. Returns states and the
    number of respawns that used the real / a sampled spawn point."""
    predictions, matched, sampled = [], 0, 0
    rows = torch.arange(window.shape[0], device=window.device)[:, None]
    slots = torch.arange(window.shape[2], device=window.device)[None]
    for step in range(future_actions.shape[1]):
        next_action = future_actions[:, step]
        current = window[:, -1]
        dead = current[..., R.DEAD] > 0.5
        run = R.trailing_run_length(window[..., R.DEAD] > 0.5, dim=1)
        respawning = dead & (run >= R.RESPAWN_FRAMES)
        death_logit = model.hit(window, actions, next_action) * model.death_scale + model.death_bias
        dies = torch.bernoulli(torch.sigmoid(death_logit).nan_to_num(0.0), generator=generator).bool() & ~dead
        spawn_logits = (model.spawn(current) if model.spawn is not None
                        else current.new_zeros(*current.shape[:-1], R.NUM_SPAWNS))
        spawn = torch.multinomial(torch.softmax(spawn_logits.nan_to_num(0.0, 0.0, 0.0), -1).flatten(0, 1), 1,
                                  generator=generator).view(dead.shape)
        onset = (first_frame[:, None] + step - run + 1).clamp(0, lookup.shape[1] - 1)   # this death's first dead frame
        real = lookup[rows, onset, slots]
        use_real = respawning & (real >= 0)
        spawn = torch.where(use_real, real, spawn)
        matched += int(use_real.sum())
        sampled += int((respawning & ~use_real).sum())
        out = model.step(window, actions, next_action, events={"dies": dies, "spawn": spawn}, compute_events=False)
        predictions.append(out["next"])
        window = torch.cat([window[:, 1:], out["next"][:, None]], 1)
        actions = torch.cat([actions[:, 1:], next_action[:, None]], 1)
    return torch.stack(predictions, 1), matched, sampled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/simple_fps_paper_ablations/final/seed0/best.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("dataset_custom_shared_skins"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=Path("rollouts/simple_fps_30s"))
    parser.add_argument("--frames", type=int, default=12000, help="episode length used by the protocol")
    parser.add_argument("--context", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--windows", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--respawn", choices=("sample", "gt"), default="sample",
                        help="gt: a predicted death within --match-frames of a real death of that player "
                             "respawns at the real spawn point; other deaths sample one")
    parser.add_argument("--match-frames", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _, _ = load_checkpoint(args.checkpoint, device)
    model.eval()
    if model.window != args.context:
        raise ValueError(f"model window {model.window} != context {args.context}")
    starts = window_starts(args.frames, args.context, args.horizon, args.interval, args.windows)
    length = args.context + args.horizon

    # One job per (episode, POV, window); the POVs of a window share inputs but are sampled independently.
    episodes, jobs = [], []
    for directory in sorted((args.data_root / args.split).iterdir()):
        if not (directory / "states.npz").exists():
            continue
        state_file, action_file = np.load(directory / "states.npz"), np.load(directory / "actions.npz")
        if not np.array_equal(state_file["ticks"], action_file["ticks"]):
            raise ValueError(f"{directory.name}: state and action ticks differ")
        if len(state_file["ticks"]) < args.frames:
            raise ValueError(f"{directory.name}: {len(state_file['ticks'])} frames < {args.frames}")
        episodes.append({
            "name": directory.name,
            "states": torch.from_numpy(state_file["states"].astype(np.float32)),                 # [T, P, 13]
            "actions": torch.from_numpy(np.concatenate([action_file["keys"], action_file["look"]], -1)
                                        .transpose(1, 0, 2).astype(np.float32)),                  # [T, P, 8]
            "ticks": state_file["ticks"], "players": state_file["players"], "slots": state_file["slots"]})
        episodes[-1]["lookup"] = gt_spawn_lookup(episodes[-1]["states"], args.match_frames)
        e = len(episodes) - 1
        for player in state_file["players"].tolist():
            for k, start in enumerate(starts):
                jobs.append((e, int(player), k, start))
    print(f"{len(episodes)} episodes, {len(jobs)} rollouts, window starts {starts}", flush=True)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    manifest = []
    true_onsets = sampled_onsets = 0
    respawns = {"gt": 0, "sampled": 0}
    with torch.no_grad():
        for begin in range(0, len(jobs), args.batch_size):
            chunk = jobs[begin:begin + args.batch_size]
            frames = torch.stack([torch.arange(start, start + length) for _, _, _, start in chunk])        # [B, L]
            states = torch.stack([episodes[e]["states"][f] for (e, *_), f in zip(chunk, frames)]).to(device)
            actions = torch.stack([episodes[e]["actions"][f] for (e, *_), f in zip(chunk, frames)]).to(device)
            c = args.context
            if args.respawn == "gt":
                lookup = torch.stack([episodes[e]["lookup"] for e, *_ in chunk]).to(device)            # [B, T, P]
                first = torch.tensor([start + c - 1 for *_, start in chunk], device=device)
                generated, matched, unmatched = rollout_gt_respawn(model, states[:, :c], actions[:, :c],
                                                                   actions[:, c:], first, lookup, generator)
                respawns["gt"] += matched
                respawns["sampled"] += unmatched
            else:
                generated = rollout(model, states[:, :c], actions[:, :c], actions[:, c:], events="sample",
                                    generator=generator)                                               # [B, H, P, 13]
            output = torch.cat([states[:, :c], generated], 1).cpu().numpy().astype(np.float32)
            if not np.isfinite(output).all():
                raise RuntimeError("non-finite state in rollout")
            onset = lambda x: int(((x[:, :-1, :, R.DEAD] <= 0.5) & (x[:, 1:, :, R.DEAD] > 0.5)).sum())
            true_onsets += onset(states[:, c - 1:])
            sampled_onsets += onset(torch.cat([states[:, c - 1:c], generated], 1))
            for (e, player, k, start), rows in zip(chunk, output):
                episode = episodes[e]
                path = args.out / args.split / episode["name"] / f"player_{player}" / f"window_{k:02d}"
                path.mkdir(parents=True, exist_ok=True)
                np.savez(path / "states.npz", states=rows, ticks=episode["ticks"][start:start + length],
                         players=episode["players"], slots=episode["slots"])
                manifest.append({"episode": episode["name"], "player": player, "window": k,
                                 "path": str(path.relative_to(args.out).as_posix()),
                                 "start_frame": start, "context_frames": [start, start + c - 1],
                                 "generated_frames": [start + c, start + length - 1]})
            print(f"{min(begin + args.batch_size, len(jobs))}/{len(jobs)}", flush=True)

    minutes = len(jobs) * args.horizon * R.DT / 60.0
    summary = {"checkpoint": str(args.checkpoint.as_posix()), "split": args.split, "seed": args.seed,
               "events": "sample (model deaths and spawn points; independent per POV)" if args.respawn == "sample"
               else f"sampled deaths; a death within {args.match_frames} frames of a real death of the same "
                    "player respawns at the real spawn point, other deaths sample one; independent per POV",
               "respawns": respawns if args.respawn == "gt" else None,
               "actions": "recorded, all four players", "frames": args.frames, "context": args.context,
               "horizon": args.horizon, "interval": args.interval, "window_starts": starts,
               "file_layout": "states [context+horizon, 4, 13]; rows 0..context-1 are ground truth",
               "deaths_per_minute": {"sampled": sampled_onsets / minutes, "true": true_onsets / minutes},
               "rollouts": manifest}
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({key: value for key, value in summary.items() if key != "rollouts"}, indent=1))


if __name__ == "__main__":
    main()
