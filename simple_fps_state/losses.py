from __future__ import annotations

import torch
import torch.nn.functional as F

from . import rules as R

DEFAULT_LOSS_WEIGHTS = {"velocity": 1.0, "position": 1.0, "grounded": 0.2, "death": 1.0, "spawn": 0.1, "view": 1.0,
                        "rollout_position": 1.0, "rollout_velocity": 0.2}


def teacher_events(current: torch.Tensor, target: torch.Tensor) -> dict:
    return {"dies": (target[..., R.DEAD] > 0.5) & (current[..., R.DEAD] < 0.5),
            "spawn": R.nearest_spawn(target[..., R.POS])}


def transition_masks(out: dict, current: torch.Tensor, target: torch.Tensor) -> dict:
    """Which rows each loss applies to. Rows where the death-timer rule disagrees with the data
    (the rare 60-frame deaths) are dropped everywhere."""
    true_respawn = (current[..., R.DEAD] > 0.5) & (target[..., R.DEAD] < 0.5)
    consistent = (out["respawning"] == true_respawn) & ~(out["staying_dead"] & (target[..., R.DEAD] < 0.5))
    moving = consistent & ~out["staying_dead"]
    return {"moving": moving, "velocity": moving & ~out["dies"],
            "alive": consistent & (current[..., R.DEAD] < 0.5),
            "respawn": consistent & out["respawning"]}


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    while mask.dim() < values.dim():
        mask = mask[..., None]
    denominator = mask.expand_as(values).sum().clamp_min(1.0)
    return (values * mask).sum() / denominator


def teacher_forced_loss(model, batch: dict, weights: dict) -> tuple[torch.Tensor, dict]:
    window, actions = batch["window"], batch["actions"]
    target, next_action = batch["future_states"][:, 0], batch["future_actions"][:, 0]
    current = window[:, -1]
    out = model.step(window, actions, next_action, events=teacher_events(current, target))
    masks = transition_masks(out, current, target)
    velocity_target = (target[..., R.VEL] - out["prior_velocity"]) / model.velocity_residual_std
    position_target = (target[..., R.POS] - out["prior_position"]) / model.position_residual_std
    terms = {
        "velocity": _masked_mean(F.smooth_l1_loss(out["velocity_correction"], velocity_target, reduction="none"),
                                 masks["velocity"]),
        "position": _masked_mean(F.smooth_l1_loss(out["position_correction"], position_target, reduction="none"),
                                 masks["moving"]),
        "grounded": _masked_mean(F.binary_cross_entropy_with_logits(
            out["grounded_logit"], target[..., R.GROUNDED], reduction="none"), masks["moving"]),
        "death": _masked_mean(F.binary_cross_entropy_with_logits(
            out["death_logit"], target[..., R.DEAD], reduction="none"), masks["alive"]),
    }
    if out["view_correction"] is not None:
        view_target = torch.stack([R.wrap_angle(target[..., R.YAW] - out["prior_yaw"]),
                                   target[..., R.PITCH] - out["prior_pitch"]], -1) / model.view_residual_std
        terms["view"] = _masked_mean(F.smooth_l1_loss(out["view_correction"], view_target, reduction="none"),
                                     masks["velocity"])
    spawn_target = R.nearest_spawn(target[..., R.POS])
    if model.spawn is None:                                   # uniform spawn choice: nothing to learn
        total = sum(weights[name] * value for name, value in terms.items())
        return total, {name: value.detach() for name, value in terms.items()}
    spawn_loss = F.cross_entropy(out["spawn_logits"].flatten(0, 1), spawn_target.flatten(), reduction="none")
    terms["spawn"] = _masked_mean(spawn_loss.view_as(spawn_target).float(), masks["respawn"])
    total = sum(weights[name] * value for name, value in terms.items())
    return total, {name: value.detach() for name, value in terms.items()}


def rollout(model, window, actions, future_actions, future_states=None, events: str = "teacher",
            use_residual: bool = True, generator=None) -> torch.Tensor:
    """Feed predictions back for H steps with the recorded actions. Returns [B, H, P, 13].

    events="teacher" takes deaths and spawn points from future_states (isolates motion drift);
    "argmax"/"sample" let the model decide them.
    """
    predictions = []
    for step in range(future_actions.shape[1]):
        teacher = events == "teacher"
        event_values = teacher_events(window[:, -1], future_states[:, step]) if teacher else None
        out = model.step(window, actions, future_actions[:, step], events=event_values, mode=events,
                         compute_events=not teacher, use_residual=use_residual, generator=generator)
        next_state = out["next"]
        predictions.append(next_state)
        window = torch.cat([window[:, 1:], next_state[:, None]], 1)
        actions = torch.cat([actions[:, 1:], future_actions[:, step, None]], 1)
    return torch.stack(predictions, 1)


def rollout_loss(model, batch: dict, horizon: int, weights: dict) -> tuple[torch.Tensor, dict]:
    future_states = batch["future_states"][:, :horizon]
    predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"][:, :horizon],
                        future_states, events="teacher")
    both_alive = (predicted[..., R.DEAD] < 0.5) & (future_states[..., R.DEAD] < 0.5)
    position = F.smooth_l1_loss(predicted[..., R.POS], future_states[..., R.POS], beta=0.05, reduction="none")
    velocity = F.smooth_l1_loss(predicted[..., R.VEL] / R.MAX_SPEED, future_states[..., R.VEL] / R.MAX_SPEED,
                                beta=0.05, reduction="none")
    terms = {"rollout_position": _masked_mean(position, both_alive),
             "rollout_velocity": _masked_mean(velocity, both_alive)}
    total = sum(weights[name] * value for name, value in terms.items())
    return total, {name: value.detach() for name, value in terms.items()}
