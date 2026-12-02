"""Episode loading, window sampling and the [.., 4, 16] model-facing format."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import rules as R

FORMATTED_DIM = 16
NORMALIZED = 10            # raw columns 0:10 are standardized; 10, 11 stay binary


@dataclass
class Normalization:
    mean: torch.Tensor           # [10]
    std: torch.Tensor            # [10]
    relative_mean: torch.Tensor  # [3]
    relative_std: torch.Tensor   # [3]

    @classmethod
    def load(cls, root: Path) -> "Normalization":
        root = Path(root)
        absolute = json.loads((root / "normalization.json").read_text())
        relative = json.loads((root / "relative_normalization.json").read_text())
        return cls.from_dict({"mean": absolute["mean"], "std": absolute["std"],
                              "relative_mean": relative["mean"], "relative_std": relative["std"]})

    @classmethod
    def from_dict(cls, values: dict) -> "Normalization":
        return cls(**{key: torch.tensor(values[key], dtype=torch.float32)
                      for key in ("mean", "std", "relative_mean", "relative_std")})

    def as_dict(self) -> dict:
        return {key: getattr(self, key).tolist() for key in ("mean", "std", "relative_mean", "relative_std")}

    def to(self, device) -> "Normalization":
        return Normalization(*(getattr(self, key).to(device) for key in ("mean", "std", "relative_mean", "relative_std")))


def format_states(raw: torch.Tensor, pov_slot: torch.Tensor, norm: Normalization) -> torch.Tensor:
    """Raw [..., P, 13] -> model format [..., P, 16] for the camera player in pov_slot.

    pov_slot must broadcast to raw.shape[:-2] (e.g. [B, 1] for a [B, T, P, 13] window).
    """
    players = raw.shape[-2]
    pov = torch.as_tensor(pov_slot, device=raw.device).long().expand(raw.shape[:-2])
    is_pov = torch.nn.functional.one_hot(pov, players).to(raw.dtype)            # [..., P]
    pov_position = (raw[..., R.POS] * is_pov[..., None]).sum(-2, keepdim=True)
    relative = (raw[..., R.POS] - pov_position - norm.relative_mean) / norm.relative_std
    return torch.cat([(raw[..., :NORMALIZED] - norm.mean) / norm.std, raw[..., R.DEAD:R.GROUNDED + 1],
                      is_pov[..., None], relative], -1)


def unformat_states(formatted: torch.Tensor, norm: Normalization) -> torch.Tensor:
    """Model format [..., P, 16] -> raw [..., P, 13]. Relative xyz and is_pov are derived, so dropped."""
    raw = torch.cat([formatted[..., :NORMALIZED] * norm.std + norm.mean, formatted[..., 10:12],
                     torch.ones_like(formatted[..., :1])], -1)
    raw[..., R.YAW] = R.wrap_angle(raw[..., R.YAW])
    return raw


@dataclass
class Episodes:
    names: list[str]
    states: torch.Tensor   # [E, T, P, 13] raw
    actions: torch.Tensor  # [E, T, P, 8]; actions[:, t] moves frame t-1 to frame t
    duplicates: dict[str, str] = field(default_factory=dict)   # dropped episode -> the kept copy

    def subset(self, keep: list[int]) -> "Episodes":
        return Episodes([self.names[i] for i in keep], self.states[keep], self.actions[keep], dict(self.duplicates))

    def to(self, device) -> "Episodes":
        return Episodes(self.names, self.states.to(device), self.actions.to(device), dict(self.duplicates))


def drop_duplicates(episodes: Episodes, tolerance: float = 0.05) -> Episodes:
    """Keep one copy of episodes whose players stay within `tolerance` metres of an earlier episode on
    every frame. Test episodes job-20478898 and job-20484910 are such a pair (at most 1.7 cm apart).
    Episodes that only share their opening (same bot seeds, diverging after 150-1100 frames) are kept."""
    keep, duplicates = [], dict(episodes.duplicates)
    for i in range(len(episodes.names)):
        copy_of = next((j for j in keep if float((episodes.states[i, ..., :3] - episodes.states[j, ..., :3])
                                                 .norm(dim=-1).max()) < tolerance), None)
        if copy_of is None:
            keep.append(i)
        else:
            duplicates[episodes.names[i]] = episodes.names[copy_of]
    result = episodes.subset(keep)
    result.duplicates = duplicates
    return result


def load_split(root: Path, split: str, deduplicate: bool = True) -> Episodes:
    """All episodes of a split as [E, T, P, *] tensors; near-identical copies are counted once."""
    names, states, actions = [], [], []
    for directory in sorted((Path(root) / split).iterdir()):
        if not (directory / "states.npz").exists():
            continue
        state_file = np.load(directory / "states.npz")
        action_file = np.load(directory / "actions.npz")
        if not np.array_equal(state_file["ticks"], action_file["ticks"]):
            raise ValueError(f"{directory.name}: state and action ticks differ")
        names.append(directory.name)
        states.append(state_file["states"].astype(np.float32))                                   # [T, P, 13]
        actions.append(np.concatenate([action_file["keys"], action_file["look"]], -1)
                       .transpose(1, 0, 2).astype(np.float32))                                     # [T, P, 8]
    if not names:
        raise FileNotFoundError(f"no episodes with states.npz under {Path(root) / split}")
    episodes = Episodes(names, torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(actions)))
    return drop_duplicates(episodes) if deduplicate else episodes


def split_validation(episodes: Episodes, count: int) -> tuple[Episodes, Episodes]:
    """Hold out whole training episodes (the last `count` by name) for model selection."""
    total = len(episodes.names)
    return episodes.subset(list(range(total - count))), episodes.subset(list(range(total - count, total)))


def sample_starts(episodes: Episodes, batch: int, window: int, horizon: int, generator=None,
                  start_fraction: float = 0.0):
    """Random (episode, t) with a window ending at t and `horizon` future frames.

    Most t have a full window of real frames (t >= window - 1). A `start_fraction` of the batch is
    drawn from the episode start instead (0 <= t < window - 1); gather pads those windows.
    """
    count, frames = episodes.states.shape[:2]
    device = episodes.states.device
    e = torch.randint(0, count, (batch,), device=device, generator=generator)
    t = torch.randint(window - 1, frames - horizon, (batch,), device=device, generator=generator)
    if start_fraction > 0:
        early = torch.rand(batch, device=device, generator=generator) < start_fraction
        t = torch.where(early, torch.randint(0, window - 1, (batch,), device=device, generator=generator), t)
    return e, t


def pad_window(states: torch.Tensor, actions: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a history shorter than `window` frames: states [B, n, P, D], actions [B, n, P, 8].

    The missing frames repeat the first state with zero actions: nothing happened before it. At an
    episode start (every player at a spawn state) this is exactly what the model sees after every
    respawn. A player dead in the first frame is treated as having just died (padded frames alive),
    so it stays dead for the full 30 frames.
    """
    missing = window - states.shape[1]
    if missing <= 0:
        return states[:, -window:], actions[:, -window:]
    first = states[:, :1].clone()
    first[..., R.DEAD] = 0.0
    return (torch.cat([first.expand(-1, missing, -1, -1), states], 1),
            torch.cat([actions.new_zeros(actions.shape[0], missing, *actions.shape[2:]), actions], 1))


def gather(episodes: Episodes, e: torch.Tensor, t: torch.Tensor, window: int, horizon: int) -> dict:
    """Windows ending at t; windows reaching before frame 0 are padded as in pad_window."""
    past = t[:, None] + torch.arange(-window + 1, 1, device=t.device)
    future = t[:, None] + torch.arange(1, horizon + 1, device=t.device)
    real = past >= 0
    past = past.clamp(min=0)
    e = e[:, None]
    states = episodes.states[e, past]
    if not bool(real.all()):
        first = states[:, :1].clone()
        first[..., R.DEAD] = 0.0
        states = torch.where(real[..., None, None], states, first)
    return {"window": states, "actions": episodes.actions[e, past] * real[..., None, None],
            "future_states": episodes.states[e, future], "future_actions": episodes.actions[e, future]}
