"""Config, checkpoint and setup helpers shared by the train and evaluate scripts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from . import rules as R
from .data import Episodes, Normalization, gather, sample_starts
from .losses import DEFAULT_LOSS_WEIGHTS, teacher_events, transition_masks
from .model import SimpleFPSStateModel

CHECKPOINT_FORMAT = "simple-fps-state-v2"   # v2: hit model with line of sight, cooldown, calibration
EVENT_PREFIXES = ("hit.", "spawn.")          # parameters selected by validation death NLL, not motion drift
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "default.yaml"


def load_config(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    for section in ("data", "model", "train", "loss", "eval"):
        config.setdefault(section, {})
    config["loss"] = {**DEFAULT_LOSS_WEIGHTS, **config["loss"]}
    return config


@torch.no_grad()
def estimate_residual_std(model: SimpleFPSStateModel, episodes: Episodes, batches: int = 32,
                          batch_size: int = 2048, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Spread of (truth - rules prior), used to scale the residual targets to unit size."""
    generator = torch.Generator(device=episodes.states.device).manual_seed(seed)
    velocity, position, view = [], [], []
    for _ in range(batches):
        e, t = sample_starts(episodes, batch_size, model.window, 1, generator)
        batch = gather(episodes, e, t, model.window, 1)
        current, target = batch["window"][:, -1], batch["future_states"][:, 0]
        out = model.step(batch["window"], batch["actions"], batch["future_actions"][:, 0],
                         events=teacher_events(current, target), compute_events=False, use_residual=False)
        masks = transition_masks(out, current, target)
        velocity.append((target[..., 3:6] - out["prior_velocity"])[masks["velocity"]])
        position.append((target[..., 0:3] - out["prior_position"])[masks["moving"]])
        view.append(torch.stack([R.wrap_angle(target[..., R.YAW] - out["prior_yaw"]),
                                 target[..., R.PITCH] - out["prior_pitch"]], -1)[masks["velocity"]])
    return (torch.cat(velocity).std(0).clamp_min(1e-3), torch.cat(position).std(0).clamp_min(1e-4),
            torch.cat(view).std(0).clamp_min(1e-4))


@torch.no_grad()
def set_occupancy(model: SimpleFPSStateModel, episodes: Episodes) -> None:
    """Open-floor maps from where living players have stood: the hit model's line of sight and,
    if enabled, the motion model's wall distances."""
    alive = episodes.states[..., R.DEAD] < 0.5
    model.hit.set_occupancy(episodes.states[..., R.POS][alive])
    if model.walls is not None:
        model.walls.set_walls(episodes.states[..., R.POS][alive])


def calibrate_death(model: SimpleFPSStateModel, episodes: Episodes, stride: int = 1) -> dict:
    """Fit death_logit = scale * raw + bias on held-out episodes (2 parameters, logistic NLL)."""
    from .evaluation import death_logits
    model.death_scale.fill_(1.0)
    model.death_bias.fill_(0.0)
    raw, labels = death_logits(model, episodes, stride=stride)
    labels = labels.float()
    params = torch.zeros(2, device=raw.device, requires_grad=True)       # log scale, bias
    optimizer = torch.optim.LBFGS([params], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(raw * params[0].exp() + params[1], labels)
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    scale, bias = float(params[0].exp()), float(params[1])
    before = float(F.binary_cross_entropy_with_logits(raw, labels))
    after = float(F.binary_cross_entropy_with_logits(raw * scale + bias, labels))
    model.death_scale.fill_(scale)
    model.death_bias.fill_(bias)
    return {"scale": scale, "bias": bias, "nll_before": before, "nll_after": after,
            "expected_before": float(torch.sigmoid(raw).sum()), "expected_after": float(torch.sigmoid(raw * scale + bias).sum()),
            "true": float(labels.sum())}


def save_checkpoint(path: Path, model: SimpleFPSStateModel, optimizer, scheduler, step: int,
                    config: dict, norm: Normalization, metrics: dict | None = None) -> None:
    torch.save({"format": CHECKPOINT_FORMAT, "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer else None,
                "scheduler": scheduler.state_dict() if scheduler else None,
                "step": step, "config": config, "normalization": norm.as_dict(), "metrics": metrics}, path)


def load_checkpoint(path: Path, device) -> tuple[SimpleFPSStateModel, Normalization, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is a {state.get('format')} checkpoint, this code reads {CHECKPOINT_FORMAT}; "
                         "retrain or check out the matching code version")
    model = SimpleFPSStateModel(**state["config"]["model"])
    model.load_state_dict(state["model"])
    return model.to(device), Normalization.from_dict(state["normalization"]).to(device), state
