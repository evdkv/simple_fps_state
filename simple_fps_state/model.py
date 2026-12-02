"""Minimal next-state model: exact rules + a motion residual MLP + a pairwise death hazard + a spawn picker.

The model works in raw world units and is independent of which player is the camera. The
[B, 40, 4, 16] interface is handled by `predict_formatted`, which converts in and out.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import rules as R
from .data import Normalization, format_states, unformat_states

STATE_FEATURES = 11   # per history frame: pos/10, vel/6, sin/cos yaw, pitch, grounded, dead
OTHER_FEATURES = 7    # per other player: relative pos/5, relative vel/6, dead
PRIOR_FEATURES = 8    # v_prior/6, (p_prior - p)/0.3, sin/cos of the new yaw
AGE_BUCKETS = 5       # shot ages 0, 1, 2, 3, >= 4 frames
SHOT_FEATURES = 13    # aim (6) + hitbox geometry (3) + line of sight (2) + cooldown (2)
HIT_RADIUS = 0.5      # scale for the horizontal miss distance; kills stop at about 0.37 m
LOOK_SCALE = (0.12, 0.08)
WALL_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))  # (x, z) steps
WALL_FEATURES = len(WALL_DIRECTIONS) + 1   # ray distance per direction + signed distance to the nearest wall
WALL_RANGE = 1.0                           # metres; a frame moves at most 0.3 m
DEATH_BASE_RATE = 0.0023


def mlp(inputs: int, hidden: int, outputs: int, layers: int, dropout: float = 0.0) -> nn.Sequential:
    modules: list[nn.Module] = []
    width = inputs
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.SiLU()]
        if dropout > 0:
            modules.append(nn.Dropout(dropout))
        width = hidden
    modules.append(nn.Linear(width, outputs))
    return nn.Sequential(*modules)


class MapEmbedding(nn.Module):
    """Learned feature grid over the fixed map's x/z plane, read with bilinear interpolation."""

    def __init__(self, channels: int, resolution: float = 0.25, extent: float = 10.5):
        super().__init__()
        cells = int(round(2 * extent / resolution)) + 1
        self.extent = extent
        self.grid = nn.Parameter(torch.randn(1, channels, cells, cells) * 0.1)

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        shape = position.shape[:-1]
        uv = (position[..., [0, 2]] / self.extent).reshape(1, -1, 1, 2).to(self.grid.dtype)
        sampled = F.grid_sample(self.grid, uv, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled[0, :, :, 0].transpose(0, 1).reshape(*shape, -1)


class WallDistance(nn.Module):
    """Fixed, fine distances from a player centre to the walls, built from where living players stood.

    The cells that player centres have occupied are the configuration space (walls grown by the player
    radius), so their edge is exactly where a collision stops a centre. For each cell: the distance
    along 8 directions to the first never-occupied cell, and the signed distance to the edge (the
    smallest ray). Inside a wall the values are negative: minus the distance back to open floor. Every
    value is clipped to WALL_RANGE and divided by it, and read with bilinear interpolation, so the
    features cross 0 at the edge with sub-cell precision. Outside the grid reads as deep inside a wall.
    """

    def __init__(self, resolution: float = 0.05, extent: float = 10.5, closing: float = 0.15):
        super().__init__()
        self.resolution, self.extent, self.closing = resolution, extent, closing
        cells = int(round(2 * extent / resolution))
        self.register_buffer("table", torch.ones(1, WALL_FEATURES, cells, cells))  # default: no walls

    @torch.no_grad()
    def set_walls(self, positions: torch.Tensor) -> None:
        """positions [N, 3] of living players (training episodes only)."""
        cells = self.table.shape[-1]
        index = ((positions[:, [0, 2]] + self.extent) / self.resolution).long().clamp(0, cells - 1)
        visited = torch.zeros(cells * cells, device=positions.device)
        visited[index[:, 1] * cells + index[:, 0]] = 1.0                      # row = z, column = x
        free = visited.view(1, 1, cells, cells)
        grow = int(round(self.closing / self.resolution))
        if grow > 0:   # closing: fill unvisited specks inside open floor (C-space walls are >= 0.7 m thick)
            free = F.max_pool2d(free, 2 * grow + 1, 1, grow)
            free = 1.0 - F.max_pool2d(1.0 - free, 2 * grow + 1, 1, grow)
        free = free[0, 0] > 0.5
        rays = []
        for dx, dz in WALL_DIRECTIONS:
            step = self.resolution * math.hypot(dx, dz)
            reach = math.ceil(WALL_RANGE / step)
            to_wall = torch.full((cells, cells), WALL_RANGE, device=free.device)
            to_floor = torch.full((cells, cells), WALL_RANGE, device=free.device)
            padded = F.pad(free.float()[None, None], (reach,) * 4, value=0.0)[0, 0] > 0.5   # outside = wall
            found_wall = torch.zeros_like(free)
            found_floor = torch.zeros_like(free)
            for k in range(1, reach + 1):
                ahead = padded[reach + k * dz: reach + k * dz + cells, reach + k * dx: reach + k * dx + cells]
                distance = min((k - 0.5) * step, WALL_RANGE)   # the edge lies between cells k-1 and k
                new_wall = ~ahead & ~found_wall
                new_floor = ahead & ~found_floor
                to_wall = torch.where(new_wall, torch.full_like(to_wall, distance), to_wall)
                to_floor = torch.where(new_floor, torch.full_like(to_floor, distance), to_floor)
                found_wall |= new_wall
                found_floor |= new_floor
            rays.append(torch.where(free, to_wall, -to_floor))
        rays = torch.stack(rays)                                               # [8, z, x]
        signed = torch.where(free, rays.min(0).values, rays.max(0).values)     # nearest edge either way
        self.table.copy_((torch.cat([rays, signed[None]]) / WALL_RANGE)[None].to(self.table))

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        """position [..., 3] -> [..., WALL_FEATURES]"""
        shape = position.shape[:-1]
        # cell centres sit at -extent + (i + 0.5) * resolution: align_corners=False maps that exactly
        uv = (position[..., [0, 2]] / self.extent).reshape(1, -1, 1, 2).to(self.table.dtype)
        sampled = F.grid_sample(self.table, uv, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled[0, :, :, 0].transpose(0, 1).reshape(*shape, -1)


def scaled_action(action: torch.Tensor) -> torch.Tensor:
    look = action[..., R.LOOK_YAW:] / action.new_tensor(LOOK_SCALE)
    return torch.cat([action[..., :R.LOOK_YAW], look], -1)


class HitModel(nn.Module):
    """P(victim dies at t+1) from every shot fired in the window (DeepSets over shooter x frame).

    Per shot it sees the measured ingredients of a kill (train split, see README):
      * aim: angle, distance, target position in the shooter's view frame;
      * hitbox geometry: horizontal miss distance of the ray from the victim's axis and the ray
        height above the victim's feet at closest approach;
      * line of sight: a fixed occupancy map (cells any player ever stood in, grown by 0.25 m)
        sampled along the shooter -> victim segment. Blocked shots kill 2.5% of the time;
      * cooldown: whether the press really fired (FIRE_COOLDOWN_FRAMES after the last real shot)
        and frames since the shooter's previous press;
      * optionally a coarse learned map embedding at both players (map_channels > 0).
    Shots before the victim's last respawn are masked out; the pooled sum covers repeated shots.
    """

    def __init__(self, window: int, hidden: int, map_channels: int, map_resolution: float,
                 dropout: float = 0.0, los_points: int = 16, occupancy_resolution: float = 0.125,
                 occupancy_dilation: float = 0.25, extent: float = 10.5, use_los: bool = True,
                 use_cooldown: bool = True, use_geometry: bool = True, shot_window: int | None = None):
        super().__init__()
        self.window, self.los_points, self.extent = window, los_points, extent
        # ablation switches: a disabled feature group is fed as zeros; shot_window keeps only the last k frames
        self.use_los, self.use_cooldown, self.use_geometry = use_los, use_cooldown, use_geometry
        self.shot_window = shot_window
        self.occupancy_resolution, self.occupancy_dilation = occupancy_resolution, occupancy_dilation
        cells = int(round(2 * extent / occupancy_resolution))
        self.register_buffer("occupancy", torch.ones(1, 1, cells, cells))   # 1 = open floor (default: no walls)
        self.map = MapEmbedding(map_channels, map_resolution) if map_channels > 0 else None
        features = SHOT_FEATURES + 2 * map_channels + AGE_BUCKETS + 1
        self.psi = mlp(features, hidden, hidden, 2, dropout)
        self.rho = mlp(hidden + 1, hidden, 1, 1)
        nn.init.constant_(self.rho[-1].bias, math.log(DEATH_BASE_RATE / (1 - DEATH_BASE_RATE)))

    @torch.no_grad()
    def set_occupancy(self, positions: torch.Tensor) -> None:
        """positions [N, 3] of living players (training episodes only)."""
        cells = self.occupancy.shape[-1]
        index = ((positions[:, [0, 2]] + self.extent) / self.occupancy_resolution).long().clamp(0, cells - 1)
        visited = torch.zeros(cells * cells, device=positions.device)
        visited[index[:, 1] * cells + index[:, 0]] = 1.0                       # row = z, column = x
        grow = int(round(self.occupancy_dilation / self.occupancy_resolution))
        grid = visited.view(1, 1, cells, cells)
        if grow > 0:
            grid = F.max_pool2d(grid, 2 * grow + 1, 1, grow)
        self.occupancy.copy_(grid.to(self.occupancy))

    def line_of_sight(self, shooter_xz: torch.Tensor, victim_xz: torch.Tensor) -> torch.Tensor:
        """Open-floor values sampled along each segment: [..., 2] x2 -> [..., los_points]."""
        fractions = torch.linspace(0.05, 0.95, self.los_points, device=shooter_xz.device, dtype=shooter_xz.dtype)
        points = shooter_xz[..., None, :] + fractions[:, None] * (victim_xz - shooter_xz)[..., None, :]
        shape = points.shape[:-1]
        uv = (points / self.extent).reshape(1, -1, 1, 2).to(self.occupancy.dtype)
        sampled = F.grid_sample(self.occupancy, uv, mode="bilinear", padding_mode="zeros", align_corners=False)
        return sampled.reshape(*shape)

    @staticmethod
    def cooldown(fired: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """fired [B, W, P] presses -> (really fired, frames since the previous press capped at 10)."""
        batch, frames, players = fired.shape
        last_shot = torch.full((batch, players), -100, device=fired.device)
        last_press = torch.full((batch, players), -100, device=fired.device)
        real, since = [], []
        for k in range(frames):
            press = fired[:, k]
            shot = press & (k - last_shot >= R.FIRE_COOLDOWN_FRAMES)
            since.append((k - last_press).clamp(max=10))
            last_shot = torch.where(shot, k, last_shot)
            last_press = torch.where(press, k, last_press)
            real.append(shot)
        return torch.stack(real, 1), torch.stack(since, 1).float()

    def forward(self, window: torch.Tensor, actions: torch.Tensor, next_action: torch.Tensor) -> torch.Tensor:
        batch, frames, players, _ = window.shape
        shots = torch.cat([actions[:, 1:], next_action[:, None]], 1)            # shots[:, k] leaves window frame k
        yaw, pitch = R.integrate_view(window[..., R.YAW], window[..., R.PITCH], shots)
        position = window[..., R.POS]
        alive = window[..., R.DEAD] < 0.5
        fired = (shots[..., R.FIRE] > 0) & alive
        real, since_press = self.cooldown(fired)
        # victim alive from frame k through the end of the window (no respawn in between)
        alive_since = torch.flip(torch.cumprod(torch.flip(alive.int(), [1]), 1), [1]).bool()
        age = torch.arange(frames - 1, -1, -1, device=window.device)
        if self.shot_window is not None and self.shot_window < frames:
            # older shots are dropped; the cooldown above still saw the whole window
            keep = slice(frames - self.shot_window, frames)
            position, yaw, pitch, fired = position[:, keep], yaw[:, keep], pitch[:, keep], fired[:, keep]
            real, since_press, alive_since, age = real[:, keep], since_press[:, keep], alive_since[:, keep], age[keep]
        kept = age.shape[0]
        # victim j on dim 2, shooter i on dim 3
        eye = position + position.new_tensor([0.0, R.EYE_HEIGHT, 0.0])
        target = position + position.new_tensor([0.0, R.TARGET_HEIGHT, 0.0])
        offset = target[:, :, :, None] - eye[:, :, None, :]                     # [B, W, Pv, Ps, 3]
        distance = offset.norm(dim=-1).clamp_min(1e-3)
        forward = R.forward_vector(yaw, pitch)[:, :, None]
        cosine = ((forward * offset).sum(-1) / distance).clamp(-1 + 1e-6, 1 - 1e-6)
        shooter_yaw = yaw[:, :, None]
        right = torch.stack([torch.cos(shooter_yaw), torch.zeros_like(shooter_yaw), -torch.sin(shooter_yaw)], -1)
        ahead = torch.stack([-torch.sin(shooter_yaw), torch.zeros_like(shooter_yaw), -torch.cos(shooter_yaw)], -1)
        local = torch.stack([(offset * right).sum(-1), offset[..., 1], (offset * ahead).sum(-1)], -1) / 10.0
        # closest approach of the ray to the victim's vertical axis
        feet = position[:, :, :, None] - eye[:, :, None, :]
        flat, feet_flat = forward[..., [0, 2]], feet[..., [0, 2]]
        along = (feet_flat * flat).sum(-1) / (flat * flat).sum(-1).clamp_min(1e-6)
        miss = (feet_flat - along[..., None] * flat).norm(dim=-1)
        height = along * forward[..., 1] - feet[..., 1]
        geometry = torch.stack([(miss / HIT_RADIUS).clamp(max=4.0), ((height - 0.9) / 0.9).clamp(-4.0, 4.0),
                                (along > 0).float()], -1)
        sight = self.line_of_sight(position[:, :, None, :, [0, 2]].expand(-1, -1, players, -1, -1),
                                   position[:, :, :, None, [0, 2]].expand(-1, -1, -1, players, -1))
        sight = torch.stack([sight.amin(-1), sight.mean(-1)], -1)
        cooldown = torch.stack([real.float(), since_press / 10.0], -1)[:, :, None].expand(-1, -1, players, -1, -1)
        age_features = torch.cat([F.one_hot(age.clamp(max=AGE_BUCKETS - 1), AGE_BUCKETS).float(),
                                  (age.float() / frames)[:, None]], -1)
        shape = (batch, kept, players, players)
        if not self.use_geometry:
            geometry = torch.zeros_like(geometry)
        if not self.use_los:
            sight = torch.zeros_like(sight)
        if not self.use_cooldown:
            cooldown = torch.zeros_like(cooldown)
        parts = [cosine[..., None], torch.acos(cosine)[..., None] / 0.2, distance[..., None] / 10.0, local,
                 geometry, sight, cooldown]
        if self.map is not None:
            embedding = self.map(position)                                       # [B, W, P, C]
            parts += [embedding[:, :, :, None].expand(*shape, -1), embedding[:, :, None, :].expand(*shape, -1)]
        parts.append(age_features[None, :, None, None].expand(*shape, -1))
        features = torch.cat(parts, -1)
        not_self = ~torch.eye(players, dtype=torch.bool, device=window.device)
        valid = fired[:, :, None, :] & alive_since[:, :, :, None] & not_self
        encoded = self.psi(features) * valid[..., None]
        pooled = encoded.sum(dim=(1, 3))                                         # [B, Pv, H]
        count = valid.sum(dim=(1, 3)).float()[..., None]
        return self.rho(torch.cat([pooled, torch.log1p(count)], -1))[..., 0]


class SpawnModel(nn.Module):
    """Which of the 8 spawn points a respawning player gets, from distances to living enemies."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(R.NUM_SPAWNS))
        self.net = mlp(3, hidden, 1, 2)

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        players = current.shape[-2]
        points = R.spawn_points(current.device, current.dtype)
        distance = (current[..., None, [0, 2]] - points).norm(dim=-1)            # [B, Pq, 8]
        alive = current[..., R.DEAD] < 0.5
        other = alive[:, None, :] & ~torch.eye(players, dtype=torch.bool, device=current.device)  # [B, Pj, Pq]
        pair = distance[:, None].expand(-1, players, -1, -1)                     # [B, Pj, Pq, 8]
        nearest = torch.where(other[..., None], pair, torch.full_like(pair, 30.0)).amin(2).clamp(max=30.0)
        mean = (pair * other[..., None]).sum(2) / other.sum(2, keepdim=True).clamp_min(1)
        close = ((pair < 4.0) & other[..., None]).sum(2).float()
        return self.net(torch.stack([nearest / 10.0, mean / 10.0, close], -1))[..., 0] + self.bias


class SimpleFPSStateModel(nn.Module):
    def __init__(self, window: int = 40, history: int = 3, hidden: int = 256, layers: int = 3,
                 map_channels: int = 16, map_resolution: float = 0.25, hit_hidden: int = 64,
                 hit_map_channels: int = 4, hit_map_resolution: float = 1.0, hit_dropout: float = 0.1,
                 los_points: int = 16, motion_prior: bool = True, position_correction: bool = True,
                 exact_view: bool = True, map_at_prior: bool = True, action_history: bool = True,
                 use_others: bool = True, hit_los: bool = True, hit_cooldown: bool = True,
                 hit_geometry: bool = True, hit_shot_window: int | None = None, spawn_model: bool = True,
                 wall_features: bool = False, wall_resolution: float = 0.05, map_limits: bool = True):
        """The switches after los_points exist for ablations; their defaults are the full model.

        motion_prior=False: the motion MLP corrects a copy of the current state instead of the physics guess.
        position_correction=False: position comes only from integrating the corrected velocity.
        exact_view=False: yaw and pitch are learned (copy + MLP correction) instead of summed from look.
        map_at_prior=False: the motion map is read at the current position only.
        action_history=False: the motion MLP sees only the next action.
        use_others=False: the motion MLP does not see the other players.
        spawn_model=False: the spawn point is chosen uniformly (the measured choice is near uniform).
        wall_features=True: the motion MLP also sees fine distances to the walls (WallDistance) at the
        current and at the physics-guess position.
        map_limits=False: predicted positions are not held inside the map (rules.limit_to_map).
        """
        super().__init__()
        self.window, self.history = window, history
        self.use_motion_prior, self.use_position_correction = motion_prior, position_correction
        self.map_limits = map_limits
        self.exact_view, self.map_at_prior = exact_view, map_at_prior
        self.action_history, self.use_others = action_history, use_others
        self.motion_map = MapEmbedding(map_channels, map_resolution) if map_channels > 0 else None
        map_reads = 2 if map_at_prior else 1
        self.walls = WallDistance(wall_resolution) if wall_features else None
        inputs = (history * STATE_FEATURES + ((history if action_history else 0) + 1) * R.ACTION_DIM
                  + PRIOR_FEATURES + map_reads * map_channels + (3 * OTHER_FEATURES if use_others else 0) + 2
                  + (2 * WALL_FEATURES if wall_features else 0))
        outputs = 7 if exact_view else 9
        self.motion = mlp(inputs, hidden, outputs, layers)  # dv (3), dp (3), grounded logit, [dyaw, dpitch]
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)                # starts as the rules-only model
        self.hit = HitModel(window, hit_hidden, hit_map_channels, hit_map_resolution, hit_dropout, los_points,
                            use_los=hit_los, use_cooldown=hit_cooldown, use_geometry=hit_geometry,
                            shot_window=hit_shot_window)
        self.spawn = SpawnModel() if spawn_model else None
        # death_logit = death_scale * raw + death_bias, fitted on validation after training
        self.register_buffer("death_scale", torch.ones(()))
        self.register_buffer("death_bias", torch.zeros(()))
        self.register_buffer("velocity_residual_std", torch.ones(3))
        self.register_buffer("position_residual_std", torch.ones(3))
        if not exact_view:
            self.register_buffer("view_residual_std", torch.ones(2))

    def set_residual_std(self, velocity: torch.Tensor, position: torch.Tensor, view: torch.Tensor | None = None) -> None:
        if view is not None and not self.exact_view:
            self.view_residual_std.copy_(view)
        self.velocity_residual_std.copy_(velocity)
        self.position_residual_std.copy_(position)

    #  motion
    def _motion_features(self, history, actions, next_action, prior_position, prior_velocity, prior_yaw,
                         dies, respawning):
        current = history[:, -1]
        frames = torch.cat([history[..., R.POS] / 10.0, history[..., R.VEL] / R.MAX_SPEED,
                            torch.sin(history[..., R.YAW:R.YAW + 1]), torch.cos(history[..., R.YAW:R.YAW + 1]),
                            history[..., R.PITCH:R.PITCH + 1], history[..., R.DEAD:R.GROUNDED + 1]], -1)
        frames = frames.permute(0, 2, 1, 3).flatten(2)                                     # [B, P, H*11]
        acts = torch.cat([actions[:, -self.history:], next_action[:, None]], 1) if self.action_history \
            else next_action[:, None]
        acts = scaled_action(acts).permute(0, 2, 1, 3).flatten(2)                          # [B, P, (H+1)*8]
        prior = torch.cat([prior_velocity / R.MAX_SPEED, (prior_position - current[..., R.POS]) / 0.3,
                           torch.sin(prior_yaw)[..., None], torch.cos(prior_yaw)[..., None]], -1)
        if self.motion_map is None:
            maps = current.new_zeros(*current.shape[:-1], 0)
        elif self.map_at_prior:
            maps = torch.cat([self.motion_map(current[..., R.POS]), self.motion_map(prior_position)], -1)
        else:
            maps = self.motion_map(current[..., R.POS])
        if self.walls is not None:
            maps = torch.cat([maps, self.walls(current[..., R.POS]), self.walls(prior_position)], -1)
        flags = torch.stack([dies.float(), respawning.float()], -1)
        if not self.use_others:
            return torch.cat([frames, acts, prior, maps, flags], -1)
        # other players sorted by horizontal distance
        players = current.shape[1]
        relative = current[:, None, :, R.POS] - current[:, :, None, R.POS]                # [B, Pj, Pq, 3]
        distance = relative[..., [0, 2]].norm(dim=-1)
        distance = distance + torch.eye(players, device=current.device) * 1e6
        order = distance.argsort(-1)[..., :players - 1]                                    # [B, Pj, P-1]
        rel_velocity = current[:, None, :, R.VEL] - current[:, :, None, R.VEL]
        others = torch.cat([relative / 5.0, rel_velocity / R.MAX_SPEED,
                            current[:, None, :, R.DEAD:R.DEAD + 1].expand(-1, players, -1, -1)], -1)
        others = torch.gather(others, 2, order[..., None].expand(-1, -1, -1, OTHER_FEATURES)).flatten(2)
        return torch.cat([frames, acts, prior, maps, others, flags], -1)

    #  step
    def step(self, window: torch.Tensor, actions: torch.Tensor, next_action: torch.Tensor,
             events: dict | None = None, mode: str = "argmax", compute_events: bool = True,
             use_residual: bool = True, generator: torch.Generator | None = None) -> dict:
        """One transition in raw units.

        window [B, W, P, 13] frames t-W+1..t, actions [B, W, P, 8] (actions[:, k] led into window frame k),
        next_action [B, P, 8] (moves t -> t+1). events = {"dies": bool [B, P], "spawn": long [B, P]}
        forces the discrete outcomes (teacher forcing); otherwise they are drawn according to `mode`
        ("argmax" or "sample").
        """
        current = window[:, -1]
        dead = current[..., R.DEAD] > 0.5
        run = R.trailing_run_length(window[..., R.DEAD] > 0.5, dim=1)
        respawning = dead & (run >= R.RESPAWN_FRAMES)
        staying_dead = dead & ~respawning

        death_logit = spawn_logits = None
        if compute_events:
            death_logit = self.hit(window, actions, next_action) * self.death_scale + self.death_bias
            spawn_logits = (self.spawn(current) if self.spawn is not None
                            else current.new_zeros(*current.shape[:-1], R.NUM_SPAWNS))
        if events is not None:
            dies, spawn = events["dies"] & ~dead, events["spawn"]
        elif mode == "sample":
            # A non-finite logit (a diverged state, e.g. a player kilometres off the map) means no event,
            # as in argmax mode, where NaN > 0 is False; bernoulli/multinomial would assert on it.
            dies = torch.bernoulli(torch.sigmoid(death_logit).nan_to_num(0.0),
                                   generator=generator).bool() & ~dead
            spawn = torch.multinomial(torch.softmax(spawn_logits.nan_to_num(0.0, 0.0, 0.0), -1).flatten(0, 1), 1,
                                      generator=generator).view(dead.shape)
        else:
            dies = (death_logit > 0) & ~dead
            spawn = spawn_logits.argmax(-1)

        # A respawning player moves from its spawn state, with the spawn state as its whole history.
        history = window[:, -self.history:]
        fresh = R.spawn_states(spawn, window.dtype)
        history = torch.where(respawning[:, None, :, None], fresh[:, None], history)
        start = history[:, -1]
        prior_action = next_action
        if not self.exact_view:                      # no look integration: view starts as a copy
            prior_action = torch.cat([next_action[..., :R.LOOK_YAW], torch.zeros_like(next_action[..., R.LOOK_YAW:])], -1)
        prior_position, prior_velocity, yaw, pitch, prior_grounded = R.motion_prior(start, prior_action)
        if not self.use_motion_prior:                # no physics guess: corrections apply to a copy
            prior_position, prior_velocity = start[..., R.POS], start[..., R.VEL]
            prior_grounded = start[..., R.GROUNDED] > 0.5
        prior_yaw, prior_pitch = yaw, pitch
        grounded_logit = 4.0 * (2.0 * prior_grounded.float() - 1.0)
        correction = torch.zeros(*dead.shape, self.motion[-1].out_features, device=window.device, dtype=window.dtype)
        if use_residual:
            correction = self.motion(self._motion_features(history, actions, next_action, prior_position,
                                                           prior_velocity, yaw, dies, respawning))
        velocity_correction, position_correction = correction[..., 0:3], correction[..., 3:6]
        grounded_logit = grounded_logit + correction[..., 6]
        velocity = prior_velocity + velocity_correction * self.velocity_residual_std
        position = prior_position + position_correction * self.position_residual_std
        velocity = torch.where(dies[..., None], torch.zeros_like(velocity), velocity)   # corpses do not move
        if not self.use_position_correction:
            position = start[..., R.POS] + 0.5 * (start[..., R.VEL] + velocity) * R.DT
        if self.map_limits:
            position, velocity = R.limit_to_map(position, velocity)
        view_correction = None
        if not self.exact_view:
            view_correction = correction[..., 7:9]
            yaw = R.wrap_angle(prior_yaw + view_correction[..., 0] * self.view_residual_std[0])
            pitch = (prior_pitch + view_correction[..., 1] * self.view_residual_std[1]).clamp(-R.PITCH_LIMIT, R.PITCH_LIMIT)

        moved = torch.zeros_like(current)
        moved[..., R.POS] = position
        moved[..., R.VEL] = velocity
        moved[..., R.YAW] = yaw
        moved[..., R.PITCH] = pitch
        moved[..., R.DEAD] = dies.to(window.dtype)
        moved[..., R.GROUNDED] = (grounded_logit > 0).to(window.dtype)
        moved[..., R.SLOT_FLAG] = 1.0
        next_state = torch.where(staying_dead[..., None], current, moved)
        return {"next": next_state, "velocity_correction": velocity_correction,
                "position_correction": position_correction, "prior_velocity": prior_velocity,
                "prior_position": prior_position, "grounded_logit": grounded_logit,
                "view_correction": view_correction, "prior_yaw": prior_yaw, "prior_pitch": prior_pitch,
                "death_logit": death_logit, "spawn_logits": spawn_logits, "dies": dies,
                "respawning": respawning, "staying_dead": staying_dead}

    #  public interface
    @torch.no_grad()
    def predict_formatted(self, window: torch.Tensor, actions: torch.Tensor, next_action: torch.Tensor,
                          pov_slot: torch.Tensor, norm: Normalization, mode: str = "argmax",
                          generator: torch.Generator | None = None) -> torch.Tensor:
        """[B, 40, 4, 16] window + actions [B, 40, 4, 8] + next action [B, 4, 8] -> next frame [B, 4, 16]."""
        raw = unformat_states(window, norm)
        out = self.step(raw, actions, next_action, mode=mode, generator=generator)
        return format_states(out["next"], pov_slot, norm)
