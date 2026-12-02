"""Exact game rules measured from the simple-FPS data. None of this is learned.

Measured on the 48 training episodes (see README.md for the numbers):
- yaw[t] = wrap(yaw[t-1] + look_yaw[t]) to 1e-7, pitch the same plus a clamp.
- Gravity is exactly 18 m/s^2, a jump sets vy to 6.5, horizontal speed is 6 m/s times the input.
- A dead player is frozen bit-for-bit for exactly 30 frames, then appears at one of eight
  spawn points with pitch 0 and yaw 0 (spawn z > 0) or -pi (spawn z < 0).
"""
from __future__ import annotations

import math

import torch

DT = 0.05                  # one 20 Hz frame = 3 physics ticks at 60 Hz
MAX_SPEED = 6.0
GRAVITY = 18.0
JUMP_VELOCITY = 6.5
# vy observed on the frame a jump starts (median 6.2): the jump tick falls somewhere in the 3-tick window.
JUMP_FRAME_VY = JUMP_VELOCITY - GRAVITY * DT / 3.0
PITCH_LIMIT = 1.45         # observed maximum; the minimum seen is -1.02 (never reached the clamp)
RESPAWN_FRAMES = 30        # a death lasts exactly 30 frames (20 of 5223 train deaths last 60)
SPAWN_HEIGHT = 0.1
EYE_HEIGHT = 1.5           # only used to build aim features; the hit model learns the real geometry
TARGET_HEIGHT = 1.0
FIRE_COOLDOWN_FRAMES = 5   # a fire press within 5 frames (0.25 s) of the last real shot does nothing:
                           # such presses kill 2.5% of the time vs 58% for real shots (train split)
SPAWN_POINTS_XZ = ((-7.0, -5.0), (-7.0, 5.0), (-5.0, -7.0), (-5.0, 7.0),
                   (5.0, -7.0), (5.0, 7.0), (7.0, -5.0), (7.0, 5.0))
NUM_SPAWNS = len(SPAWN_POINTS_XZ)
# Map limits. Living players in every split stay within x -9.65..10.00, z -9.67..9.99 and y >= -0.01:
# nothing is below the floor at y = 0 and nobody gets past the outer walls.
FLOOR_Y = 0.0
MAP_LIMIT = 10.05

# Raw state columns, as stored in states.npz.
POS = slice(0, 3)
VEL = slice(3, 6)
RX, YAW, RZ, PITCH, DEAD, GROUNDED, SLOT_FLAG = 6, 7, 8, 9, 10, 11, 12
STATE_DIM = 13
# Action columns: keys (forward, back, right, left, fire, jump) then look (yaw, pitch).
# The key order is not documented; it was identified from optical flow and muzzle flashes.
FORWARD, BACK, RIGHT, LEFT, FIRE, JUMP, LOOK_YAW, LOOK_PITCH = range(8)
ACTION_DIM = 8


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def integrate_view(yaw: torch.Tensor, pitch: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return wrap_angle(yaw + action[..., LOOK_YAW]), (pitch + action[..., LOOK_PITCH]).clamp(-PITCH_LIMIT, PITCH_LIMIT)


def forward_vector(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Godot camera looks along local -Z; yaw rotates about +Y."""
    return torch.stack([-torch.sin(yaw) * torch.cos(pitch), torch.sin(pitch), -torch.cos(yaw) * torch.cos(pitch)], -1)


def wish_velocity(action: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Horizontal velocity the input asks for: local (right - left, back - forward) rotated by yaw, 6 m/s cap."""
    wx = action[..., RIGHT] - action[..., LEFT]
    wz = action[..., BACK] - action[..., FORWARD]
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vz = wx * c + wz * s, -wx * s + wz * c
    # same as hypot(vx, vz).clamp_min(1), but hypot's gradient is NaN at (0, 0) (no movement key held),
    # which matters once yaw carries gradients (learned-view ablation)
    scale = MAX_SPEED / (vx * vx + vz * vz).clamp_min(1.0).sqrt()
    return torch.stack([vx * scale, torch.zeros_like(vx), vz * scale], -1)


def motion_prior(state: torch.Tensor, action: torch.Tensor):
    """Rules-only next position, velocity, view and grounded flag for a living player.

    Exact when the player moves freely; wrong at walls, landings and some bot decision ticks,
    which is what the learned residual fixes.
    """
    yaw, pitch = integrate_view(state[..., YAW], state[..., PITCH], action)
    grounded = state[..., GROUNDED] > 0.5
    jump = action[..., JUMP] > 0
    vy = torch.where(grounded & jump, torch.full_like(yaw, JUMP_FRAME_VY),
                     torch.where(grounded, torch.zeros_like(yaw), state[..., 4] - GRAVITY * DT))
    velocity = wish_velocity(action, yaw)
    velocity = torch.stack([velocity[..., 0], vy, velocity[..., 2]], -1)
    position = state[..., POS] + 0.5 * (state[..., VEL] + velocity) * DT
    landed = ~grounded & (position[..., 1] < 0.01) & (vy <= 0)
    grounded_next = (grounded & ~jump) | landed
    return position, velocity, yaw, pitch, grounded_next


def limit_to_map(position: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hold a predicted position inside the map (above the floor, inside the outer walls).

    A held coordinate also loses the velocity component that points further out, as a collision would.
    Without this, a prediction that slips through the floor or an outer wall leaves the region the model was
    trained on and never comes back (rollouts drifted kilometres away).
    """
    low = position.new_tensor([-MAP_LIMIT, FLOOR_Y, -MAP_LIMIT])
    high = position.new_tensor([MAP_LIMIT, float("inf"), MAP_LIMIT])
    limited = torch.maximum(torch.minimum(position, high), low)
    velocity = torch.where(position < low, velocity.clamp_min(0.0), velocity)
    velocity = torch.where(position > high, velocity.clamp_max(0.0), velocity)
    return limited, velocity


def trailing_run_length(flags: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Number of consecutive True values ending at the last index along dim."""
    flipped = torch.flip(flags.to(torch.int32), [dim])
    return torch.cumprod(flipped, dim).sum(dim)


def spawn_points(device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(SPAWN_POINTS_XZ, device=device, dtype=dtype)


def spawn_states(index: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """State of a freshly spawned player (identical to frame 0 of every episode)."""
    xz = spawn_points(index.device, dtype)[index]
    state = torch.zeros(*index.shape, STATE_DIM, device=index.device, dtype=dtype)
    state[..., 0] = xz[..., 0]
    state[..., 1] = SPAWN_HEIGHT
    state[..., 2] = xz[..., 1]
    state[..., YAW] = torch.where(xz[..., 1] > 0, torch.zeros_like(xz[..., 1]), torch.full_like(xz[..., 1], -math.pi))
    state[..., SLOT_FLAG] = 1.0
    return state


def nearest_spawn(position: torch.Tensor) -> torch.Tensor:
    points = spawn_points(position.device, position.dtype)
    distance = (position[..., None, [0, 2]] - points).norm(dim=-1)
    return distance.argmin(-1)
