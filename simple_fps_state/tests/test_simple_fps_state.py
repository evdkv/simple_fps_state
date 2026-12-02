import math
import unittest
from pathlib import Path

import torch

from simple_fps_state import rules as R
from simple_fps_state.data import (Episodes, Normalization, format_states, gather, load_split, pad_window,
                                   sample_starts, unformat_states)
from simple_fps_state.losses import DEFAULT_LOSS_WEIGHTS, rollout, rollout_loss, teacher_forced_loss
from simple_fps_state.model import HitModel, SimpleFPSStateModel
from simple_fps_state.training import calibrate_death, set_occupancy

DATA_ROOT = Path(__file__).resolve().parents[2] / "dataset_custom_shared_skins"
NORM = Normalization.from_dict({"mean": [4.1, 0.25, 4.6, 0.33, 0.017, 0.27, 0.0, -0.17, 0.0, -0.14],
                                "std": [5.6, 0.43, 5.3, 2.4, 2.15, 2.46, 1.0, 1.81, 1.0, 0.148],
                                "relative_mean": [0.0, 0.0, 0.0], "relative_std": [6.8, 0.5, 6.5]})


def alive_window(batch=2, frames=40, players=4) -> torch.Tensor:
    torch.manual_seed(0)
    state = torch.zeros(batch, frames, players, R.STATE_DIM)
    state[..., 0] = torch.rand(batch, 1, players) * 10 - 5
    state[..., 2] = torch.rand(batch, 1, players) * 10 - 5
    state[..., R.YAW] = torch.rand(batch, 1, players) * 6 - 3
    state[..., R.GROUNDED] = 1.0
    state[..., R.SLOT_FLAG] = 1.0
    return state


class FormatTests(unittest.TestCase):
    def test_round_trip_and_pov_fields(self):
        raw = alive_window()
        raw[..., 3:6] = torch.randn(2, 40, 4, 3)
        raw[..., R.YAW] = torch.rand(2, 40, 4) * 2 * math.pi - math.pi
        pov = torch.tensor([2, 0])
        formatted = format_states(raw, pov[:, None], NORM)
        self.assertEqual(formatted.shape, (2, 40, 4, 16))
        self.assertTrue(torch.equal(formatted[..., 12].argmax(-1), pov[:, None].expand(2, 40)))
        self.assertEqual(float(formatted[..., 12].sum()), 2 * 40)
        pov_rows = formatted[torch.arange(2), :, pov]
        self.assertTrue(torch.allclose(pov_rows[..., 13:16], torch.zeros_like(pov_rows[..., 13:16])))
        expected = (raw[0, :, 1, :3] - raw[0, :, 2, :3]) / NORM.relative_std
        self.assertTrue(torch.allclose(formatted[0, :, 1, 13:16], expected, atol=1e-5))
        back = unformat_states(formatted, NORM)
        self.assertTrue(torch.allclose(back, raw, atol=1e-5))


class RuleTests(unittest.TestCase):
    def test_trailing_run_length(self):
        flags = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0]], dtype=torch.bool)[..., None]
        self.assertEqual(R.trailing_run_length(flags, dim=1)[..., 0].tolist(), [3, 1, 0])

    def test_spawn_yaw_depends_on_side(self):
        state = R.spawn_states(torch.arange(R.NUM_SPAWNS))
        for row, (x, z) in zip(state, R.SPAWN_POINTS_XZ):
            self.assertAlmostEqual(float(row[R.YAW]), 0.0 if z > 0 else -math.pi, places=6)
            self.assertEqual((float(row[0]), float(row[2])), (x, z))

    def test_gravity_and_jump(self):
        state = torch.zeros(3, R.STATE_DIM)
        state[0, R.GROUNDED] = 1.0                    # standing
        state[1, R.GROUNDED] = 1.0                    # jumping
        state[2, 1], state[2, 4] = 1.0, 2.0           # airborne, rising
        action = torch.zeros(3, R.ACTION_DIM)
        action[1, R.JUMP] = 1 / 3
        _, velocity, *_ = R.motion_prior(state, action)
        self.assertAlmostEqual(float(velocity[0, 1]), 0.0)
        self.assertAlmostEqual(float(velocity[1, 1]), R.JUMP_FRAME_VY, places=5)
        self.assertAlmostEqual(float(velocity[2, 1]), 2.0 - R.GRAVITY * R.DT, places=5)


class HitFeatureTests(unittest.TestCase):
    def test_cooldown_suppresses_presses_within_five_frames(self):
        fired = torch.zeros(1, 12, 1, dtype=torch.bool)
        fired[0, [0, 2, 4, 5, 9, 11], 0] = True
        real, since = HitModel.cooldown(fired)
        self.assertEqual(torch.nonzero(real[0, :, 0]).flatten().tolist(), [0, 5, 11])
        self.assertEqual(float(since[0, 2, 0]), 2.0)
        self.assertEqual(float(since[0, 0, 0]), 10.0)

    def test_line_of_sight_blocked_by_unvisited_band(self):
        hit = HitModel(window=40, hidden=8, map_channels=0, map_resolution=1.0)
        z = torch.linspace(-8, 8, 400)
        floor = [torch.stack([torch.full_like(z, x), torch.zeros_like(z), z], -1)
                 for x in torch.linspace(-8, 8, 400) if abs(float(x)) > 1.0]   # a 2 m wall band around x = 0
        hit.set_occupancy(torch.cat(floor))
        same_side = hit.line_of_sight(torch.tensor([[-5.0, 0.0]]), torch.tensor([[-2.0, 3.0]]))
        across = hit.line_of_sight(torch.tensor([[-5.0, 0.0]]), torch.tensor([[5.0, 0.0]]))
        self.assertEqual(float(same_side.amin()), 1.0)
        self.assertEqual(float(across.amin()), 0.0)


class PaddingTests(unittest.TestCase):
    def test_gather_pads_like_pad_window_and_keeps_full_windows(self):
        torch.manual_seed(0)
        states = alive_window(batch=1, frames=60)[0]
        states[..., 0] += torch.arange(60.0)[:, None] * 0.01           # every frame distinct
        actions = torch.rand(60, 4, 8)
        episodes = Episodes(["a"], states[None], actions[None])
        for t in (0, 5, 38):
            got = gather(episodes, torch.tensor([0]), torch.tensor([t]), 40, 2)
            want_s, want_a = pad_window(states[None, :t + 1], actions[None, :t + 1], 40)
            self.assertTrue(torch.equal(got["window"], want_s))
            self.assertTrue(torch.equal(got["actions"], want_a))
            self.assertTrue((got["actions"][0, :39 - t] == 0).all())
        full = gather(episodes, torch.tensor([0]), torch.tensor([45]), 40, 2)
        self.assertTrue(torch.equal(full["window"][0], states[6:46]))
        self.assertTrue(torch.equal(full["actions"][0], actions[6:46]))

    def test_dead_first_frame_counts_as_just_died(self):
        states = alive_window(batch=1, frames=1)
        states[..., 0, R.DEAD] = 1.0
        window, _ = pad_window(states, torch.zeros(1, 1, 4, 8), 40)
        run = R.trailing_run_length(window[..., R.DEAD] > 0.5, dim=1)
        self.assertEqual(run.tolist(), [[1, 0, 0, 0]])

    def test_start_fraction_draws_early_frames(self):
        episodes = Episodes(["a"], torch.zeros(1, 500, 4, 13), torch.zeros(1, 500, 4, 8))
        g = torch.Generator().manual_seed(0)
        _, t = sample_starts(episodes, 4000, 40, 24, g, start_fraction=0.25)
        self.assertAlmostEqual(float((t < 39).float().mean()), 0.25, delta=0.03)
        _, t = sample_starts(episodes, 4000, 40, 24, g)
        self.assertTrue(bool((t >= 39).all()))


class StepTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleFPSStateModel(hidden=32, map_channels=4, hit_hidden=16, hit_map_channels=4)

    def test_zero_initialised_model_equals_rules(self):
        window, actions = alive_window(), torch.rand(2, 40, 4, R.ACTION_DIM) * 0.1
        next_action = torch.rand(2, 4, R.ACTION_DIM) * 0.1
        learned = self.model.step(window, actions, next_action)["next"]
        rules = self.model.step(window, actions, next_action, use_residual=False)["next"]
        self.assertTrue(torch.allclose(learned, rules))

    def test_dead_frozen_then_respawn_after_30_frames(self):
        window = alive_window()
        window[0, -10:, 0, R.DEAD] = 1.0             # player 0 of sample 0 dead for 10 frames -> stays dead
        window[1, -30:, 0, R.DEAD] = 1.0             # player 0 of sample 1 dead for 30 frames -> respawns
        window[..., R.VEL] = 0.0
        actions, next_action = torch.zeros(2, 40, 4, R.ACTION_DIM), torch.zeros(2, 4, R.ACTION_DIM)
        events = {"dies": torch.zeros(2, 4, dtype=torch.bool), "spawn": torch.full((2, 4), 5)}
        out = self.model.step(window, actions, next_action, events=events, use_residual=False)
        self.assertTrue(torch.equal(out["next"][0, 0], window[0, -1, 0]))
        respawned = out["next"][1, 0]
        self.assertEqual(float(respawned[R.DEAD]), 0.0)
        self.assertEqual((float(respawned[0]), float(respawned[2])), R.SPAWN_POINTS_XZ[5])
        self.assertEqual(float(respawned[R.YAW]), 0.0)

    def test_dying_player_stops(self):
        window = alive_window()
        window[..., 3] = 6.0
        next_action = torch.zeros(2, 4, R.ACTION_DIM)
        next_action[..., R.BACK] = 1.0
        events = {"dies": torch.zeros(2, 4, dtype=torch.bool), "spawn": torch.zeros(2, 4, dtype=torch.long)}
        events["dies"][0, 1] = True
        out = self.model.step(window, torch.zeros(2, 40, 4, R.ACTION_DIM), next_action, events=events)
        self.assertEqual(float(out["next"][0, 1, R.DEAD]), 1.0)
        self.assertTrue(torch.equal(out["next"][0, 1, R.VEL], torch.zeros(3)))
        self.assertGreater(float(out["next"][0, 0, R.VEL].norm()), 5.9)

    def test_predict_formatted_shape(self):
        formatted = format_states(alive_window(), torch.tensor([[1], [3]]), NORM)
        out = self.model.predict_formatted(formatted, torch.zeros(2, 40, 4, R.ACTION_DIM),
                                           torch.zeros(2, 4, R.ACTION_DIM), torch.tensor([1, 3]), NORM)
        self.assertEqual(out.shape, (2, 4, 16))
        self.assertEqual(out[..., 12].argmax(-1).tolist(), [1, 3])


@unittest.skipUnless((DATA_ROOT / "test").exists(), "dataset not present")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        episodes = load_split(DATA_ROOT, "test")
        cls.episodes = episodes.subset([0])
        cls.norm = Normalization.load(DATA_ROOT)

    def test_rules_reproduce_view_and_spawn_states(self):
        states, actions = self.episodes.states[0], self.episodes.actions[0]
        alive = (states[:-1, :, R.DEAD] < 0.5) & (states[1:, :, R.DEAD] < 0.5)
        yaw, pitch = R.integrate_view(states[:-1, :, R.YAW], states[:-1, :, R.PITCH], actions[1:])
        self.assertLess(float(R.wrap_angle(yaw - states[1:, :, R.YAW])[alive].abs().max()), 1e-5)
        self.assertLess(float((pitch - states[1:, :, R.PITCH])[alive].abs().max()), 1e-4)
        first = R.spawn_states(R.nearest_spawn(states[0, :, R.POS]))
        self.assertTrue(torch.allclose(first, states[0], atol=1e-5))

    def test_formatting_round_trip_on_real_states(self):
        raw = self.episodes.states[0, :40][None]
        back = unformat_states(format_states(raw, torch.tensor([[2]]), self.norm), self.norm)
        self.assertTrue(torch.allclose(back, raw, atol=1e-4))

    def test_losses_backpropagate(self):
        model = SimpleFPSStateModel(hidden=32, map_channels=4, hit_hidden=16, hit_map_channels=4)
        e, t = torch.zeros(8, dtype=torch.long), torch.arange(100, 900, 100)
        batch = gather(self.episodes, e, t, 40, 6)
        loss, terms = teacher_forced_loss(model, batch, DEFAULT_LOSS_WEIGHTS)
        extra, _ = rollout_loss(model, batch, 6, DEFAULT_LOSS_WEIGHTS)
        (loss + extra).backward()
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))
        self.assertIsNotNone(model.motion[0].weight.grad)
        self.assertIsNotNone(model.hit.psi[0].weight.grad)
        predicted = rollout(model, batch["window"], batch["actions"], batch["future_actions"],
                            batch["future_states"], events="sample")
        self.assertEqual(predicted.shape, (8, 6, 4, R.STATE_DIM))

    def test_occupancy_and_calibration(self):
        model = SimpleFPSStateModel(hidden=32, map_channels=4, hit_hidden=16, hit_map_channels=4)
        set_occupancy(model, self.episodes)
        self.assertTrue(0.5 < float(model.hit.occupancy.mean()) < 0.95)
        result = calibrate_death(model, self.episodes, stride=7)
        self.assertLessEqual(result["nll_after"], result["nll_before"] + 1e-6)
        self.assertAlmostEqual(float(model.death_bias), result["bias"], places=5)


class WallDistanceTests(unittest.TestCase):
    def test_distances_in_a_walled_room(self):
        from simple_fps_state.model import WallDistance
        # open floor: x in [-2, 2], z in [-1, 1], densely visited
        x, z = torch.meshgrid(torch.arange(-1.99, 2.0, 0.02), torch.arange(-0.99, 1.0, 0.02), indexing="ij")
        positions = torch.stack([x.flatten(), torch.zeros(x.numel()), z.flatten()], -1)
        walls = WallDistance(resolution=0.05, closing=0.0)
        walls.set_walls(positions)
        f = walls(torch.tensor([[1.7, 0.0, 0.0], [0.0, 0.0, 0.6], [2.2, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(f[0, 0]), 0.3, delta=0.03)    # +x ray from 0.3 m before the wall
        self.assertAlmostEqual(float(f[0, 8]), 0.3, delta=0.03)    # nearest wall is the same one
        self.assertAlmostEqual(float(f[1, 2]), 0.4, delta=0.03)    # +z ray
        self.assertAlmostEqual(float(f[1, 6]), 1.0, delta=0.001)   # -z: farther than the 1 m range
        self.assertLess(float(f[2, 8]), -0.15)                     # 0.2 m inside the wall: negative
        self.assertAlmostEqual(float(f[3, 8]), 1.0, delta=0.03)    # centre: walls 1 m away, clipped
        model = SimpleFPSStateModel(wall_features=True)
        self.assertIsNotNone(model.walls)


class MapLimitTests(unittest.TestCase):
    def test_positions_are_held_inside_the_map(self):
        position = torch.tensor([[11.0, -0.5, 3.0], [1.0, 0.5, -12.0], [2.0, 1.0, 3.0]])
        velocity = torch.tensor([[6.0, -9.0, 1.0], [-1.0, -2.0, -6.0], [6.0, -9.0, 6.0]])
        limited, velocity_out = R.limit_to_map(position, velocity)
        self.assertTrue(torch.equal(limited[0], torch.tensor([R.MAP_LIMIT, R.FLOOR_Y, 3.0])))
        self.assertTrue(torch.equal(velocity_out[0], torch.tensor([0.0, 0.0, 1.0])))   # outward parts removed
        self.assertTrue(torch.equal(limited[1], torch.tensor([1.0, 0.5, -R.MAP_LIMIT])))
        self.assertTrue(torch.equal(velocity_out[1], torch.tensor([-1.0, -2.0, 0.0])))
        self.assertTrue(torch.equal(limited[2], position[2]))                           # inside: unchanged
        self.assertTrue(torch.equal(velocity_out[2], velocity[2]))


if __name__ == "__main__":
    unittest.main()
