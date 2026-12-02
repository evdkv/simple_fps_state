"""Metrics: one-step accuracy against copy / rules-only baselines, death and spawn quality, rollout drift."""
from __future__ import annotations

import math

import torch

from . import rules as R
from .data import Episodes, Normalization, format_states, gather, unformat_states
from .losses import rollout, teacher_events, transition_masks

FEATURES = ["px", "py", "pz", "vx", "vy", "vz", "yaw", "pitch"]
COLUMNS = [0, 1, 2, 3, 4, 5, R.YAW, R.PITCH]
FORMATTED_FEATURES = ["px", "py", "pz", "vx", "vy", "vz", "rx", "yaw", "rz", "pitch", "dead", "grounded", "is_pov",
                      "rel_x", "rel_y", "rel_z"]


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.sum() == 0:
        return float("nan")
    order = scores.argsort(descending=True)
    hits = labels[order].float()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1, device=hits.device)
    return float((precision * hits).sum() / hits.sum())


def _difference(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    difference = prediction[..., COLUMNS] - target[..., COLUMNS]
    difference[..., 6] = R.wrap_angle(difference[..., 6])
    return difference


@torch.no_grad()
def one_step_metrics(model, episodes: Episodes, norm: Normalization, batch_size: int = 4096,
                     stride: int = 1) -> dict:
    """Teacher-forced one-step error over every transition (alive -> alive rows), in normalized units."""
    model.eval()
    window = model.window
    count, frames = episodes.states.shape[:2]
    scale = norm.std[COLUMNS].to(episodes.states.device)
    sums = {name: torch.zeros(len(COLUMNS), device=episodes.states.device) for name in ("model", "rules", "copy")}
    rows = 0
    grounded_correct = grounded_rows = 0
    death_scores, death_labels, spawn_nll, spawn_correct, spawn_rows = [], [], 0.0, 0, 0
    starts = [(e, t) for e in range(count) for t in range(window - 1, frames - 1, stride)]
    for begin in range(0, len(starts), batch_size):
        chunk = torch.tensor(starts[begin:begin + batch_size], device=episodes.states.device)
        batch = gather(episodes, chunk[:, 0], chunk[:, 1], window, 1)
        current, target = batch["window"][:, -1], batch["future_states"][:, 0]
        next_action = batch["future_actions"][:, 0]
        events = teacher_events(current, target)
        out = model.step(batch["window"], batch["actions"], next_action, events=events)
        rules = model.step(batch["window"], batch["actions"], next_action, events=events,
                           compute_events=False, use_residual=False)
        masks = transition_masks(out, current, target)
        alive_both = masks["alive"] & (target[..., R.DEAD] < 0.5)
        for name, prediction in (("model", out["next"]), ("rules", rules["next"]), ("copy", current)):
            sums[name] += (_difference(prediction, target)[alive_both] ** 2).sum(0)
        rows += int(alive_both.sum())
        grounded_correct += int(((out["grounded_logit"] > 0) == (target[..., R.GROUNDED] > 0.5))[masks["moving"]].sum())
        grounded_rows += int(masks["moving"].sum())
        death_scores.append(out["death_logit"][masks["alive"]])
        death_labels.append(events["dies"][masks["alive"]])
        if masks["respawn"].any():
            logits = out["spawn_logits"][masks["respawn"]]
            labels = R.nearest_spawn(target[..., R.POS])[masks["respawn"]]
            spawn_nll += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
            spawn_correct += int((logits.argmax(-1) == labels).sum())
            spawn_rows += int(masks["respawn"].sum())
    scores, labels = torch.cat(death_scores), torch.cat(death_labels)
    probabilities = torch.sigmoid(scores)
    result = {"rows": rows}
    for name, total in sums.items():
        result[f"rmse_{name}"] = dict(zip(FEATURES, (torch.sqrt(total / max(rows, 1)) / scale).tolist()))
    result["grounded_accuracy"] = grounded_correct / max(grounded_rows, 1)
    result["death"] = {"average_precision": average_precision(scores, labels),
                       "base_rate": float(labels.float().mean()),
                       "expected_per_episode": float(probabilities.sum()) / count * stride,
                       "true_per_episode": float(labels.sum()) / count * stride,
                       "nll": float(torch.nn.functional.binary_cross_entropy(probabilities, labels.float()))}
    result["spawn"] = {"accuracy": spawn_correct / max(spawn_rows, 1),
                       "nll": spawn_nll / max(spawn_rows, 1), "uniform_nll": math.log(R.NUM_SPAWNS)}
    return result


@torch.no_grad()
def death_logits(model, episodes: Episodes, batch_size: int = 4096, stride: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Death logits and labels over every alive player transition (with the model's current calibration)."""
    model.eval()
    window = model.window
    count, frames = episodes.states.shape[:2]
    starts = [(e, t) for e in range(count) for t in range(window - 1, frames - 1, stride)]
    scores, labels = [], []
    for begin in range(0, len(starts), batch_size):
        chunk = torch.tensor(starts[begin:begin + batch_size], device=episodes.states.device)
        batch = gather(episodes, chunk[:, 0], chunk[:, 1], window, 1)
        current, target = batch["window"][:, -1], batch["future_states"][:, 0]
        events = teacher_events(current, target)
        out = model.step(batch["window"], batch["actions"], batch["future_actions"][:, 0], events=events,
                         use_residual=False)
        alive = transition_masks(out, current, target)["alive"]
        scores.append(out["death_logit"][alive])
        labels.append(events["dies"][alive])
    return torch.cat(scores), torch.cat(labels)


@torch.no_grad()
def rollout_metrics(model, episodes: Episodes, starts_per_episode: int = 32, horizon: int = 100,
                    batch_size: int = 128, seed: int = 0, use_residual: bool = True) -> dict:
    """Open-loop rollouts with recorded actions and teacher deaths/spawns: position (m) and view (deg) drift."""
    model.eval()
    window = model.window
    count, frames = episodes.states.shape[:2]
    generator = torch.Generator().manual_seed(seed)
    t = torch.randint(window - 1, frames - horizon, (count, starts_per_episode), generator=generator)
    e = torch.arange(count)[:, None].expand_as(t)
    e, t = e.flatten().to(episodes.states.device), t.flatten().to(episodes.states.device)
    position_sum = torch.zeros(horizon, device=episodes.states.device)
    view_sum = torch.zeros(horizon, device=episodes.states.device)
    weight = torch.zeros(horizon, device=episodes.states.device)
    for begin in range(0, len(e), batch_size):
        batch = gather(episodes, e[begin:begin + batch_size], t[begin:begin + batch_size], window, horizon)
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events="teacher", use_residual=use_residual)
        truth = batch["future_states"]
        alive = ((predicted[..., R.DEAD] < 0.5) & (truth[..., R.DEAD] < 0.5)).float()
        position_error = (predicted[..., R.POS] - truth[..., R.POS]).norm(dim=-1)
        yaw_error = R.wrap_angle(predicted[..., R.YAW] - truth[..., R.YAW]).abs()
        view_error = torch.rad2deg(torch.hypot(yaw_error, predicted[..., R.PITCH] - truth[..., R.PITCH]))
        position_sum += (position_error * alive).sum(dim=(0, 2))
        view_sum += (view_error * alive).sum(dim=(0, 2))
        weight += alive.sum(dim=(0, 2))
    position = (position_sum / weight.clamp_min(1)).tolist()
    view = (view_sum / weight.clamp_min(1)).tolist()
    marks = {"0.05s": 0, "1s": 19, "5s": horizon - 1}
    return {"position_m": {key: position[index] for key, index in marks.items() if index < horizon},
            "position_mean_m": sum(position) / horizon,
            "view_deg": {key: view[index] for key, index in marks.items() if index < horizon}}


@torch.no_grad()
def episode_start_metrics(model, episodes: Episodes, horizon: int = 100, later_frames: int = 1000,
                          use_residual: bool = True) -> dict:
    """Rollouts that start at the first frame of every episode (window = frame 0 padded), with the
    recorded actions and teacher deaths/spawns, plus one-step position error on frames 1..window-1
    (padded windows) against frames window..window+later_frames-1 (full windows). Metres."""
    model.eval()
    window = model.window
    count = episodes.states.shape[0]
    device = episodes.states.device
    e = torch.arange(count, device=device)
    batch = gather(episodes, e, torch.zeros_like(e), window, horizon)
    predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"], batch["future_states"],
                        events="teacher", use_residual=use_residual)
    truth = batch["future_states"]
    alive = ((predicted[..., R.DEAD] < 0.5) & (truth[..., R.DEAD] < 0.5)).float()
    error = ((predicted[..., R.POS] - truth[..., R.POS]).norm(dim=-1) * alive).sum(dim=(0, 2))
    position = (error / alive.sum(dim=(0, 2)).clamp_min(1)).tolist()

    def one_step(ts: range) -> float:
        total, rows = 0.0, 0
        for t0 in range(ts.start, ts.stop, 256):
            t = torch.arange(t0, min(t0 + 256, ts.stop), device=device)
            ee, tt = e[:, None].expand(-1, len(t)).flatten(), t[None].expand(count, -1).flatten()
            one = gather(episodes, ee, tt, window, 1)
            target = one["future_states"][:, 0]
            out = model.step(one["window"], one["actions"], one["future_actions"][:, 0],
                             events=teacher_events(one["window"][:, -1], target), compute_events=False,
                             use_residual=use_residual)
            ok = (one["window"][:, -1, :, R.DEAD] < 0.5) & (target[..., R.DEAD] < 0.5)
            total += float((out["next"][..., R.POS] - target[..., R.POS]).norm(dim=-1)[ok].sum())
            rows += int(ok.sum())
        return total / max(rows, 1)

    marks = {"0.05s": 0, "1s": 19, "2s": 39, "5s": horizon - 1}
    return {"rollout_position_m": {key: position[index] for key, index in marks.items() if index < horizon},
            "rollout_position_mean_m": sum(position) / horizon,
            "one_step_position_m": {f"frames 1-{window - 1} (padded window)": one_step(range(0, window - 1)),
                                    f"frames {window}-{window + later_frames - 1}":
                                        one_step(range(window - 1, window - 1 + later_frames))},
            "trajectories": int(count * episodes.states.shape[2])}


@torch.no_grad()
def full_episode_metrics(model, episodes: Episodes, samples: int = 4, seed: int = 0, use_residual: bool = True,
                         free_running: bool = True) -> dict:
    """Roll every episode out from frame 0 (padded window) to its last frame with the recorded actions.

    Motion: the real deaths and spawn points are used (teacher events), so position error measures
    motion drift; it resets when a player respawns at the true spawn point. Deaths: `samples`
    free-running rollouts per episode in which the model samples its own deaths and spawn points.
    """
    model.eval()
    window = model.window
    count, frames = episodes.states.shape[:2]
    device = episodes.states.device
    horizon = frames - 1
    e = torch.arange(count, device=device)
    batch = gather(episodes, e, torch.zeros_like(e), window, horizon)
    predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"], batch["future_states"],
                        events="teacher", use_residual=use_residual)
    truth = batch["future_states"]
    alive = (predicted[..., R.DEAD] < 0.5) & (truth[..., R.DEAD] < 0.5)
    position = (predicted[..., R.POS] - truth[..., R.POS]).norm(dim=-1)
    yaw_error = R.wrap_angle(predicted[..., R.YAW] - truth[..., R.YAW]).abs()
    view = torch.rad2deg(torch.hypot(yaw_error, predicted[..., R.PITCH] - truth[..., R.PITCH]))

    def mean_until(values: torch.Tensor, end: int) -> float:
        mask = alive[:, :end]
        return float(values[:, :end][mask].mean())

    rows = position[alive]
    outside = ((predicted[..., [0, 2]].abs() > 10.5).any(-1)) | (predicted[..., 1] < -1.0)
    # lives: alive stretches between real deaths (each starts at the true spawn point, or at frame 0)
    dead = truth[..., R.DEAD] > 0.5
    onset = torch.cat([torch.zeros_like(dead[:, :1]), ~dead[:, :-1] & dead[:, 1:]], 1)
    life = torch.cumsum(onset.long(), 1)                                               # [E, T, P]
    trajectory = torch.arange(count * position.shape[-1], device=device).view(count, 1, -1)
    key = (trajectory * (horizon + 1) + life)[alive]
    slots = count * position.shape[-1] * (horizon + 1)
    worst = position.new_zeros(slots).scatter_reduce(0, key, position[alive], "amax")
    length = position.new_zeros(slots).index_add_(0, key, torch.ones_like(key, dtype=position.dtype))
    lived = length > 0
    result = {"position_mean_m": {"first 5 s": mean_until(position, 100), "first 60 s": mean_until(position, 1200),
                                  "episode": float(rows.mean())},
              "position_median_m": float(rows.median()),
              "position_p90_m": float(rows.quantile(0.9)) if rows.numel() <= 16_000_000 else float("nan"),
              "fraction_over_1m": float((rows > 1.0).float().mean()),
              # predicted player outside the map (beyond the outer walls or below the floor)
              "outside_map_fraction": float(outside[alive].float().mean()),
              "player_episodes_left_map": int((outside & alive).any(1).sum()),
              # share of lives in which the prediction ever ends up > 1 m from the truth, overall and for
              # lives of at least 60 s (long open-loop stretches, where the along-wall offset builds up)
              "lives": int(lived.sum()),
              "lives_split_fraction": float((worst[lived] > 1.0).float().mean()),
              "lives_over_60s": int((length >= 1200).sum()),
              "lives_over_60s_split_fraction": float((worst[length >= 1200] > 1.0).float().mean())
              if bool((length >= 1200).any()) else float("nan"),
              "view_mean_deg": float(view[alive].mean()),
              "minutes": count * horizon * R.DT / 60.0}
    if free_running:
        generator = torch.Generator(device=device).manual_seed(seed)
        ee = e.repeat_interleave(samples)
        batch = gather(episodes, ee, torch.zeros_like(ee), window, horizon)
        sampled = rollout(model, batch["window"], batch["actions"], batch["future_actions"], events="sample",
                          generator=generator)
        onsets = lambda states: int((~(states[:, :-1, :, R.DEAD] > 0.5) & (states[:, 1:, :, R.DEAD] > 0.5)).sum())
        minutes = len(ee) * horizon * R.DT / 60.0
        result["free_running_deaths_per_minute"] = onsets(sampled) / minutes
        result["true_deaths_per_minute"] = onsets(batch["future_states"]) / minutes
        result["free_running_samples"] = samples
    return result


COMPONENTS = ("position_m", "velocity_mps", "view_deg", "grounded_error")


def _component_errors(predicted: torch.Tensor, truth: torch.Tensor) -> tuple[dict, torch.Tensor]:
    """Per-component error of raw states [..., 13] and the mask of rows where both are alive."""
    yaw = R.wrap_angle(predicted[..., R.YAW] - truth[..., R.YAW]).abs()
    errors = {"position_m": (predicted[..., R.POS] - truth[..., R.POS]).norm(dim=-1),
              "velocity_mps": (predicted[..., R.VEL] - truth[..., R.VEL]).norm(dim=-1),
              "view_deg": torch.rad2deg(torch.hypot(yaw, predicted[..., R.PITCH] - truth[..., R.PITCH])),
              "grounded_error": ((predicted[..., R.GROUNDED] > 0.5) != (truth[..., R.GROUNDED] > 0.5)).float()}
    return errors, (predicted[..., R.DEAD] < 0.5) & (truth[..., R.DEAD] < 0.5)


@torch.no_grad()
def component_metrics(model, episodes: Episodes, starts_per_episode: int = 32, horizon: int = 1200,
                      batch_size: int = 128, seed: int = 0, use_residual: bool = True) -> dict:
    """Error of each state component (position, velocity, view, grounded flag) over a rollout.

    Rollouts feed the predictions back with the recorded actions and the real deaths and spawn points
    (teacher events), so deaths do not enter these errors; rows count while the player is alive in both.
    "1s", "5s", "10s", "30s", "60s": error at exactly that horizon, from `starts_per_episode` random starts per episode.
    "episode": mean over every test episode rolled out from frame 0 (padded window) to its last frame;
    "episode_median" likewise, the median.
    """
    model.eval()
    window = model.window
    device = episodes.states.device
    count, frames = episodes.states.shape[:2]
    generator = torch.Generator().manual_seed(seed)
    t = torch.randint(window - 1, frames - horizon, (count, starts_per_episode), generator=generator)
    e = torch.arange(count)[:, None].expand_as(t)
    e, t = e.flatten().to(device), t.flatten().to(device)
    sums = {name: torch.zeros(horizon, device=device) for name in COMPONENTS}
    weight = torch.zeros(horizon, device=device)
    for begin in range(0, len(e), batch_size):
        batch = gather(episodes, e[begin:begin + batch_size], t[begin:begin + batch_size], window, horizon)
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events="teacher", use_residual=use_residual)
        errors, alive = _component_errors(predicted, batch["future_states"])
        for name in COMPONENTS:
            sums[name] += (errors[name] * alive).sum(dim=(0, 2))
        weight += alive.sum(dim=(0, 2))
    marks = {"1s": 19, "5s": 99, "10s": 199, "30s": 599, "60s": 1199}
    result = {name: {key: float(sums[name][index] / weight[index].clamp_min(1)) for key, index in marks.items()
                     if index < horizon} for name in COMPONENTS}
    # whole episodes from frame 0
    first = torch.arange(count, device=device)
    batch = gather(episodes, first, torch.zeros_like(first), window, frames - 1)
    predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"], batch["future_states"],
                        events="teacher", use_residual=use_residual)
    errors, alive = _component_errors(predicted, batch["future_states"])
    for name in COMPONENTS:
        result[name]["episode"] = float(errors[name][alive].mean())
    result["position_m"]["episode_median"] = float(errors["position_m"][alive].median())
    result["random_starts"] = len(e)
    return result


@torch.no_grad()
def formatted_one_step_metrics(model, episodes: Episodes, norm: Normalization, batch_size: int = 2048,
                               mode: str = "argmax") -> dict:
    """One-step error on the [.., 4, 16] output vector, as `predict_formatted` produces it.

    Every player and frame with a full 40-frame window counts, dead and respawning players included; the
    model makes its own death and spawn calls (`mode`, argmax as in `predict_formatted`). Errors are in the
    16-vector's own units (standardized columns, binary flags, standardized relative position), with the yaw
    difference wrapped, and averaged over the 4 choices of camera player. "alive" restricts to rows where the
    player is alive in the current and the next frame (no death or respawn involved).
    """
    model.eval()
    window = model.window
    device = episodes.states.device
    norm = norm.to(device)
    count, frames = episodes.states.shape[:2]
    players = episodes.states.shape[2]
    squared = {"all": torch.zeros(16, device=device), "alive": torch.zeros(16, device=device)}
    rows = {"all": 0, "alive": 0}
    starts = [(e, t) for e in range(count) for t in range(window - 1, frames - 1)]
    generator = torch.Generator(device=device).manual_seed(0) if mode == "sample" else None
    for begin in range(0, len(starts), batch_size):
        chunk = torch.tensor(starts[begin:begin + batch_size], device=device)
        batch = gather(episodes, chunk[:, 0], chunk[:, 1], window, 1)
        zero = torch.zeros(len(chunk), 1, dtype=torch.long, device=device)
        # the interface's round trip: formatted window -> raw -> step -> raw next frame
        raw_window = unformat_states(format_states(batch["window"], zero, norm), norm)
        predicted = model.step(raw_window, batch["actions"], batch["future_actions"][:, 0], mode=mode,
                               generator=generator)["next"]
        current, target = batch["window"][:, -1], batch["future_states"][:, 0]
        alive = (current[..., R.DEAD] < 0.5) & (target[..., R.DEAD] < 0.5)
        for pov in range(players):
            slot = torch.full((len(chunk),), pov, dtype=torch.long, device=device)
            difference = format_states(predicted, slot, norm) - format_states(target, slot, norm)
            difference[..., R.YAW] = R.wrap_angle(difference[..., R.YAW] * norm.std[R.YAW]) / norm.std[R.YAW]
            squared["all"] += (difference ** 2).flatten(0, -2).sum(0)
            squared["alive"] += (difference[alive] ** 2).sum(0)
            rows["all"] += difference[..., 0].numel()
            rows["alive"] += int(alive.sum())
    result = {"mode": mode}
    for name in ("all", "alive"):
        mse = squared[name] / max(rows[name], 1)
        result[name] = {"rows": rows[name] // players, "mse": float(mse.mean()),
                        "mse_per_column": dict(zip(FORMATTED_FEATURES, mse.tolist()))}
    return result


@torch.no_grad()
def free_running_deaths(model, episodes: Episodes, starts_per_episode: int = 16, horizon: int = 100,
                        batch_size: int = 128, seed: int = 0) -> dict:
    """Let the model sample its own deaths and spawns; compare death counts with the recording."""
    model.eval()
    window = model.window
    count, frames = episodes.states.shape[:2]
    generator = torch.Generator().manual_seed(seed)
    t = torch.randint(window - 1, frames - horizon, (count, starts_per_episode), generator=generator)
    e = torch.arange(count)[:, None].expand_as(t)
    e, t = e.flatten().to(episodes.states.device), t.flatten().to(episodes.states.device)
    device_generator = torch.Generator(device=episodes.states.device).manual_seed(seed)
    predicted_deaths = true_deaths = 0
    for begin in range(0, len(e), batch_size):
        batch = gather(episodes, e[begin:begin + batch_size], t[begin:begin + batch_size], window, horizon)
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            events="sample", generator=device_generator)
        for states, history in ((predicted, batch["window"]), (batch["future_states"], batch["window"])):
            dead = torch.cat([history[:, -1:, :, R.DEAD], states[..., R.DEAD]], 1) > 0.5
            onsets = int((~dead[:, :-1] & dead[:, 1:]).sum())
            if states is predicted:
                predicted_deaths += onsets
            else:
                true_deaths += onsets
    minutes = len(e) * horizon * R.DT / 60.0
    return {"predicted_deaths_per_minute": predicted_deaths / minutes, "true_deaths_per_minute": true_deaths / minutes}
