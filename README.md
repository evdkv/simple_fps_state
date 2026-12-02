# simple_fps_state

Minimal next-state model for the simple-FPS shared-skin dataset (`dataset_custom_shared_skins/`:
Godot 4.5, 4 bots, one fixed map, 20 Hz). It is independent of `cs2_state_model`.

## Interface

```python
from simple_fps_state.training import load_checkpoint
model, norm, _ = load_checkpoint("checkpoints/simple_fps_v2/best.pt", "cuda")
next16 = model.predict_formatted(window16,     # [B, 40, 4, 16]  the agreed model format
                                 actions,      # [B, 40, 4, 8]   actions[:, k] led into window frame k
                                 next_action,  # [B, 4, 8]       moves frame t -> t+1
                                 pov_slot,     # [B]             camera player's stable slot
                                 norm)         # -> [B, 4, 16]
```

Actions are `keys` (forward, back, right, left, fire, jump) followed by `look` (yaw, pitch). The
next state cannot be predicted without them: yaw alone is the running sum of `look`.

Deaths and respawns are the model's own: it predicts a death probability per player, and a death
freezes the player for 30 frames before it respawns at a spawn point the model picks. Pass
`mode="sample"` (and a `generator` for reproducibility) when rolling the model out as a world model.
The default `mode="argmax"` kills a player only when p(death) > 0.5 on a single frame, which
undercounts deaths, and always picks spawn 0, because the final model's spawn choice is uniform.
The evaluation's motion metrics use the real deaths and spawns instead (teacher events); see
`checkpoints/simple_fps_paper_ablations/summary.md` for which deaths each metric uses.

Internally the model converts back to raw world units, so it does not depend on which player is the
camera. `is_pov` and the relative xyz (16-vector indices 12:16) are recomputed when formatting, never
predicted. `data.format_states` / `unformat_states` are the converters; columns 6 and 8 (rx, rz) are
always 0 and on-disk column 12 is a constant-1 placeholder for `is_pov`.

## What is a rule and what is learned

Measured on the 48 training episodes:

| Part | Rule | Learned |
|---|---|---|
| yaw, pitch | `wrap(yaw + look_yaw)`, `clamp(pitch + look_pitch, ±1.45)`; error 1e-7 | no |
| vertical velocity | gravity −18 m/s², a jump sets vy to 6.5, 0 when grounded | correction |
| horizontal velocity | 6 m/s × (right−left, back−forward) rotated by yaw | correction (walls, decision timing) |
| position | `p + ½(v + v')·0.05` | correction |
| map limits | position held at y ≥ 0 (floor) and \|x\|, \|z\| ≤ 10.05 (outer walls), outward velocity zeroed; real players never leave this box | no |
| dead | 30 frames exactly, state frozen bit-for-bit | no |
| respawn | one of 8 spawn points at (±5, ±7) and (±7, ±5), y 0.1, pitch 0, yaw 0 if z > 0 else −π | which spawn point (near uniform) |
| death | a real shot with clear line of sight that passes close to the body kills; see "What kills" below | pairwise hit model |

Components (`model.py`, about 300k parameters, most of them in the motion map grid):

1. **Rules** (`rules.py`): the rows above marked "no", plus a physics guess for movement.
2. **Motion MLP** (3×256): predicts corrections to velocity, position and the grounded flag. It sees:
   - the last 3 states;
   - the last 4 actions;
   - the physics guess;
   - a learned 0.25 m map grid sampled at the player's position (this is where the walls are learned);
   - the other players sorted by distance.

   The output layer starts at zero, so an untrained model equals the rules.
3. **Hit model**: a DeepSets sum over every (shooter, frame) shot in the 40-frame window. Per shot it sees:
   - aim: angle, distance, the target's position relative to the shooter's view;
   - hitbox geometry: how far the ray passes from the victim's vertical axis, and at what height;
   - line of sight: a fixed occupancy map (every 0.125 m cell a living player stood in on the training episodes, grown by 0.25 m), sampled at 16 points along the shooter-to-victim segment. It is stored in the checkpoint;
   - cooldown: whether the press really fired (`FIRE_COOLDOWN_FRAMES` = 5 after the last real shot), and frames since the previous press;
   - a coarse learned map (1 m cells, 4 channels) at both players, and how many frames ago the shot was fired.

   Shots fired before the victim's last respawn are masked out. Training uses dropout 0.1 and weight decay 1e-3 on this part. The output logit is rescaled by `death_scale` and `death_bias`, fitted on validation after training.
4. **Spawn model**: a softmax over the 8 points, using distances to living enemies.

### What kills (measured on the 48 training episodes)

A "candidate hit" is a fire press whose ray passes within 0.45 m of the victim's vertical axis, between the feet and 1.8 m.

| Finding | Numbers |
|---|---|
| Line of sight decides most of it | blocked by the occupancy map: 2.5% kill within 2 frames; clear: 45%. 99.8% of deaths come from clear shots |
| The gun has a 5-frame (0.25 s) cooldown | presses within 5 frames of the last real shot: 2.5%; real shots: 58% |
| Hitbox is about 0.35 m in radius, below about 1.4 m | 69% at < 0.1 m from the axis, 37% at 0.30–0.37 m, 8% beyond; 27% for rays 1.4–1.8 m high |
| No accumulated health | P(death) stays at about 0.5 after 0–4 earlier clear hits, so the 40-frame window is long enough |
| Deaths follow a candidate hit | 96% within the 2 frames before; median 1 frame from the first candidate shot to death |

## Training

```bash
python simple_fps_state/scripts/train.py --out checkpoints/simple_fps_v2 [--wandb-project NAME]
python simple_fps_state/scripts/evaluate.py --checkpoint checkpoints/simple_fps_v2/best.pt --split test
python simple_fps_state/scripts/rollout_gif.py --episode 0 --start 3000 --horizon 200 \
    --out checkpoints/simple_fps_v2/rollout.gif   # predicted vs truth vs diff; --events sample, --rules-only
python simple_fps_state/scripts/rollout_gif.py --full-game --episode all \
    --checkpoint checkpoints/simple_fps_paper_ablations/final/seed0/best.pt \
    --out-dir checkpoints/simple_fps_paper_ablations/final/seed0/full_game_gifs   # whole games from frame 0, 10x speed
```

- The whole dataset sits on the GPU.
- Steps 1–12k use one-step teacher forcing; steps 12k–20k add a 24-step rollout loss on position and velocity, with the real deaths and spawns.
- 4 training episodes are held out for validation. Motion and event heads share no parameters, so `best.pt` combines the motion weights from the step with the lowest mean 5 s position drift and the hit and spawn weights from the step with the lowest death NLL. The death logit is then calibrated on the same episodes. The test split is only used by `evaluate.py`.
- Each evaluation reports copy and rules-only baselines next to the model.

Gotcha: deaths never land on frames whose index is divisible by 4. Those are the frames where the
bots don't act, so nobody fires. Any frame stride used for evaluation must be coprime with 4.

## Results (default config, 20k steps, 22 min on an RTX 5080, test split)

Source: `checkpoints/simple_fps_v2/best.pt` (motion from step 20k, hit and spawn from step 14k) and
`report_test.json`. v1 is the previous hit model (learned 0.25 m map grids at both players, no line
of sight, cooldown or hitbox features, no separate selection or calibration); its report is in
`checkpoints/simple_fps/report_test.json`. v1 checkpoints do not load with the current code.

One-step RMSE in normalized units over 533k alive-to-alive player transitions:

|  | px | py | pz | vx | vy | vz | yaw | pitch |
|---|---|---|---|---|---|---|---|---|
| copy previous | .0213 | .2271 | .0222 | .862 | .590 | .889 | .0371 | .1492 |
| rules only | .0168 | .0763 | .0149 | 1.492 | .446 | 1.193 | 0 | 0 |
| model v2 | **.0031** | **.0146** | **.0024** | **.199** | **.058** | **.165** | 0 | 0 |

| test | v1 | v2 |
|---|---|---|
| death AP (base rate 0.25%) | 0.315 | **0.870** |
| expected vs true deaths per episode, given the real states | 179 vs 109 (1.64×) | **115 vs 109 (1.05×)** |
| free-running deaths per minute (true 11.6) | 7.3 | **10.2** |
| rollout position drift, 1 s / 5 s / mean | 0.127 / 0.330 / 0.212 m | **0.124 / 0.293 / 0.199 m** |
| grounded accuracy | 99.87% | 99.87% |
| spawn NLL (uniform 2.079) | 2.04 | 2.04 |

- **Rollouts** use recorded actions and the real deaths and spawns (384 starts). Rules only: 3.4 m at 1 s and 15.4 m at 5 s. View drift is 0.
- **Deaths:** validation AP rose to 0.87 by step 8k and stayed there, so the hit model no longer overfits. Calibration on validation barely moved it (scale 0.99, bias −0.04): the model was already calibrated.
- **Free-running deaths** stay a little low. The recorded actions were aimed at the recorded positions, so once the rollout's positions or deaths diverge, replayed shots miss. Part of this gap is a property of open-loop replay, not the hit model.
- **Spawn:** the choice is essentially random, as measured.
- Which of the v2 changes mattered most has not been ablated.
