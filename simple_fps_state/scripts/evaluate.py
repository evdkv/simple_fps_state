"""Score a checkpoint (and the copy / rules-only baselines) on a split.

python simple_fps_state/scripts/evaluate.py --checkpoint checkpoints/simple_fps_v2/best.pt [--split test]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simple_fps_state.data import load_split
from simple_fps_state.evaluation import (FEATURES, component_metrics, episode_start_metrics,
                                         formatted_one_step_metrics,
                                         free_running_deaths, full_episode_metrics, one_step_metrics,
                                         rollout_metrics)
from simple_fps_state.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="JSON report path (default: next to checkpoint)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-baselines", action="store_true",
                        help="skip the rules-only rollouts (identical for every checkpoint)")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, norm, state = load_checkpoint(args.checkpoint, device)
    config = state["config"]
    root = args.data_root or Path(config["data"]["root"])
    episodes = load_split(root, args.split).to(device)
    eval_cfg = config["eval"]
    starts, horizon = eval_cfg["rollout_starts_per_episode"], eval_cfg["rollout_horizon"]

    for dropped, kept in episodes.duplicates.items():
        print(f"{dropped} duplicates {kept}; counted once")
    report = {"checkpoint": str(args.checkpoint), "step": state["step"], "split": args.split,
              "episodes": len(episodes.names), "duplicates_dropped": episodes.duplicates,
              "one_step": one_step_metrics(model, episodes, norm),
              "formatted_one_step": formatted_one_step_metrics(model, episodes, norm),
              "components": component_metrics(model, episodes),
              "rollout_model": rollout_metrics(model, episodes, starts, horizon),
              "free_running_deaths": free_running_deaths(model, episodes, horizon=horizon),
              "episode_start": episode_start_metrics(model, episodes, horizon),
              "full_episode": full_episode_metrics(model, episodes)}
    if not args.no_baselines:
        report["rollout_rules_only"] = rollout_metrics(model, episodes, starts, horizon, use_residual=False)
        report["episode_start_rules_only"] = episode_start_metrics(model, episodes, horizon, use_residual=False)
        report["full_episode_rules_only"] = full_episode_metrics(model, episodes, use_residual=False,
                                                                 free_running=False)

    one_step = report["one_step"]
    print(f"one-step RMSE, normalized units ({one_step['rows']:,} alive->alive rows)")
    print("        " + " ".join(f"{name:>7s}" for name in FEATURES))
    for name in ("copy", "rules", "model"):
        print(f"{name:7s} " + " ".join(f"{one_step[f'rmse_{name}'][f]:7.4f}" for f in FEATURES))
    print(f"grounded accuracy {one_step['grounded_accuracy']:.4f}")
    components = report["components"]
    for name, values in components.items():
        if isinstance(values, dict):
            print(f"{name}: " + ", ".join(f"{k} {v:.4f}" for k, v in values.items()))
    formatted = report["formatted_one_step"]
    print(f"16-vector one-step MSE: all rows {formatted['all']['mse']:.5f}, alive rows {formatted['alive']['mse']:.5f}")
    death, spawn = one_step["death"], one_step["spawn"]
    print(f"death: AP {death['average_precision']:.3f} (base rate {death['base_rate']:.4f}), expected "
          f"{death['expected_per_episode']:.1f} vs true {death['true_per_episode']:.1f} per episode")
    print(f"spawn: accuracy {spawn['accuracy']:.3f}, NLL {spawn['nll']:.3f} (uniform {spawn['uniform_nll']:.3f})")
    for name in [n for n in ("rollout_model", "rollout_rules_only") if n in report]:
        r = report[name]
        print(f"{name}: position drift 1 s {r['position_m']['1s']:.3f} m, 5 s {r['position_m']['5s']:.3f} m, "
              f"mean {r['position_mean_m']:.3f} m | view 5 s {r['view_deg']['5s']:.3f} deg")
    for name in [n for n in ("episode_start", "episode_start_rules_only") if n in report]:
        r = report[name]
        steps = ", ".join(f"{k} {v * 100:.2f} cm" for k, v in r["one_step_position_m"].items())
        print(f"{name}: rollout from frame 0 ({r['trajectories']} trajectories) drift 1 s "
              f"{r['rollout_position_m']['1s']:.3f} m, 2 s {r['rollout_position_m']['2s']:.3f} m, 5 s "
              f"{r['rollout_position_m']['5s']:.3f} m, mean {r['rollout_position_mean_m']:.3f} m | one-step: {steps}")
    for name in [n for n in ("full_episode", "full_episode_rules_only") if n in report]:
        r = report[name]
        means = ", ".join(f"{k} {v:.3f} m" for k, v in r["position_mean_m"].items())
        line = (f"{name}: whole episodes from frame 0 ({r['minutes']:.0f} player-min x4): mean position error {means}; "
                f"median {r['position_median_m']:.3f} m, {r['fraction_over_1m']:.1%} of frames > 1 m, "
                f"{r['player_episodes_left_map']} player-episodes left the map | view {r['view_mean_deg']:.2f} deg")
        if "lives_split_fraction" in r:
            line += (f" | lives split > 1 m {r['lives_split_fraction']:.3f} of {r['lives']} "
                     f"({r['lives_over_60s_split_fraction']:.3f} of {r['lives_over_60s']} lives >= 60 s)")
        if "free_running_deaths_per_minute" in r:
            line += (f" | free-running deaths/min {r['free_running_deaths_per_minute']:.2f} "
                     f"vs true {r['true_deaths_per_minute']:.2f}")
        print(line)
    deaths = report["free_running_deaths"]
    print(f"free-running deaths/min: predicted {deaths['predicted_deaths_per_minute']:.2f} "
          f"vs true {deaths['true_deaths_per_minute']:.2f}")

    out = args.out or args.checkpoint.with_name(f"report_{args.split}.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
