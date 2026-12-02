"""Train every ablation of the simple-FPS state machine, score each on test, and write the tables.

Two suites:
  paper        (default) the final model (configs/default.yaml) and the ablations of its important
               design choices, 3 seeds each, into checkpoints/simple_fps_paper_ablations/<name>/seed<k>/.
               Summary: mean +- std over seeds, a motion table, a death table and a full table.
  exploratory  the first sweep, one seed, every option, based on the v2 config (configs/v2.yaml), into
               checkpoints/simple_fps_ablations/<name>/. Three variants need no training; they edit the
               baseline's checkpoint (D7 selection, D8 calibration, D9 spawn).

Each run is the base config with one change, scored on the (deduplicated) test split with
evaluate.py. Runs whose report already exists are skipped, so the script can be stopped and restarted.

    python simple_fps_state/scripts/run_ablations.py                          # paper suite, 4 runs at a time
    python simple_fps_state/scripts/run_ablations.py --only final no_physics_prior
    python simple_fps_state/scripts/run_ablations.py --suite exploratory --summarize-only
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from simple_fps_state.training import DEFAULT_CONFIG, load_config  # noqa: E402

SCRIPTS = REPO / "simple_fps_state" / "scripts"
V2_CONFIG = REPO / "simple_fps_state" / "configs" / "v2.yaml"

# ---------------------------------------------------------------- paper suite (final model, 3 seeds)
# name: (table, what it tests, config overrides as {section: {key: value}})
PAPER: dict[str, tuple[str, str, dict]] = {
    "final": ("both", "final model (configs/default.yaml)", {}),
    "rollout_from_step_0": ("both", "rollout loss from step 0 instead of 12k",
                            {"train": {"rollout_start": 0}}),
    # motion design choices
    "no_physics_prior": ("motion", "MLP corrects a copy of the state instead of the physics guess",
                         {"model": {"motion_prior": False}}),
    "no_position_correction": ("motion", "position only from integrating the corrected velocity",
                               {"model": {"position_correction": False}, "loss": {"position": 0.0}}),
    "learned_view": ("motion", "yaw and pitch learned instead of summed from look",
                     {"model": {"exact_view": False}}),
    "no_motion_map": ("motion", "no learned map grid (walls) in the motion MLP", {"model": {"map_channels": 0}}),
    "no_other_players": ("motion", "motion MLP does not see the other players", {"model": {"use_others": False}}),
    "no_rollout_training": ("motion", "one-step training only", {"train": {"rollout_start": 10**9}}),
    "train_11_episodes": ("motion", "11 training episodes (default 44)", {"data": {"train_episodes": 11}}),
    "train_22_episodes": ("motion", "22 training episodes", {"data": {"train_episodes": 22}}),
    # death design choices
    "no_hitbox_geometry": ("death", "hit model without ray miss distance and height",
                           {"model": {"hit_geometry": False}}),
    "no_fire_cooldown": ("death", "hit model without the fire-cooldown features", {"model": {"hit_cooldown": False}}),
    "no_line_of_sight": ("death", "hit model without the occupancy line of sight", {"model": {"hit_los": False}}),
    "learned_map_not_features": ("death", "v1-style: a learned 0.25 m map at both players instead of the "
                                 "geometry, cooldown and line-of-sight features",
                                 {"model": {"hit_geometry": False, "hit_cooldown": False, "hit_los": False,
                                            "hit_map_channels": 8, "hit_map_resolution": 0.25}}),
    "no_hit_regularisation": ("death", "hit model without dropout and with the base weight decay",
                              {"model": {"hit_dropout": 0.0}, "train": {"hit_weight_decay": 1e-4}}),
}
PAPER_SEEDS = (0, 1, 2)

# ---------------------------------------------------------------- exploratory suite (v2 config, 1 seed)
# name: (what it tests, config overrides as {section: {key: value}})
SUITE: dict[str, tuple[str, dict]] = {
    "baseline": ("v2 default config", {}),
    # A. rules
    "A1_no_physics_prior": ("motion MLP corrects a copy of the state, not the physics guess",
                            {"model": {"motion_prior": False}}),
    "A2_no_position_correction": ("position only from integrating the corrected velocity",
                                  {"model": {"position_correction": False}, "loss": {"position": 0.0}}),
    "A3_learned_view": ("yaw and pitch learned (copy + correction) instead of summed from look",
                        {"model": {"exact_view": False}}),
    # B. motion inputs
    "B1_no_map": ("no learned map grid in the motion MLP", {"model": {"map_channels": 0}}),
    "B2_map_0.5m": ("map grid cells 0.5 m (default 0.25)", {"model": {"map_resolution": 0.5}}),
    "B2_map_0.125m": ("map grid cells 0.125 m", {"model": {"map_resolution": 0.125}}),
    "B3_map_current_only": ("map read at the current position only, not at the predicted one",
                            {"model": {"map_at_prior": False}}),
    "B4_history_1": ("motion MLP sees 1 past state (default 3)", {"model": {"history": 1}}),
    "B4_history_8": ("motion MLP sees 8 past states", {"model": {"history": 8}}),
    "B5_no_action_history": ("motion MLP sees only the next action", {"model": {"action_history": False}}),
    "B6_no_other_players": ("motion MLP does not see the other players", {"model": {"use_others": False}}),
    # C. training
    "C1_no_rollout": ("one-step training only", {"train": {"rollout_start": 10**9}}),
    "C2_horizon_12": ("rollout loss over 12 steps (default 24)", {"train": {"rollout_horizon": 12}}),
    "C2_horizon_48": ("rollout loss over 48 steps", {"train": {"rollout_horizon": 48}}),
    "C3_rollout_from_start": ("rollout loss from step 0 (default 12k)", {"train": {"rollout_start": 0}}),
    "C4_train_11_episodes": ("11 training episodes (default 44)", {"data": {"train_episodes": 11}}),
    "C4_train_22_episodes": ("22 training episodes", {"data": {"train_episodes": 22}}),
    # D. death and spawn
    "D1_no_line_of_sight": ("hit model without the occupancy line-of-sight features", {"model": {"hit_los": False}}),
    "D2_no_cooldown": ("hit model without the fire-cooldown features", {"model": {"hit_cooldown": False}}),
    "D3_no_hitbox_geometry": ("hit model without miss distance / ray height", {"model": {"hit_geometry": False}}),
    "D4_no_hit_map": ("hit model without the coarse learned map", {"model": {"hit_map_channels": 0}}),
    "D5_v1_regularisation": ("v2 features with v1 settings: 8-channel 0.25 m map, no dropout, weight decay 1e-4",
                             {"model": {"hit_map_channels": 8, "hit_map_resolution": 0.25, "hit_dropout": 0.0},
                              "train": {"hit_weight_decay": 1e-4}}),
    "D6_shots_last_5_frames": ("hit model counts only shots from the last 5 frames", {"model": {"hit_shot_window": 5}}),
    "D6_shots_last_10_frames": ("hit model counts only shots from the last 10 frames", {"model": {"hit_shot_window": 10}}),
}
# variants of the trained baseline that need no training
DERIVED: dict[str, str] = {
    "D7_single_selection": "motion and hit/spawn weights from the same (best-drift) step, calibrated",
    "D8_no_calibration": "baseline with death_scale 1, death_bias 0",
    "D9_uniform_spawn": "baseline with a uniform spawn choice",
}


def merged_config(base: Path, overrides: dict, steps: int | None, seed: int | None = None) -> dict:
    config = copy.deepcopy(load_config(base))
    for section, values in overrides.items():
        config.setdefault(section, {}).update(values)
    if steps is not None:
        config["train"]["steps"] = steps
    if seed is not None:
        config["train"]["seed"] = seed
    return config


def run(cmd: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as sink:
        sink.write(f"\n$ {' '.join(cmd)}\n")
        sink.flush()
        result = subprocess.run(cmd, cwd=REPO, stdout=sink, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[1]} failed, see {log}")


def evaluate(directory: Path, checkpoint: Path, device: str, baselines: bool = True) -> None:
    run([sys.executable, str(SCRIPTS / "evaluate.py"), "--checkpoint", str(checkpoint), "--split", "test",
         "--device", device, "--out", str(directory / "report_test.json")] + ([] if baselines else ["--no-baselines"]),
        directory / "eval.log")


def train_and_evaluate(name: str, directory: Path, config: dict, device: str) -> str:
    if (directory / "report_test.json").exists():
        return f"{name}: already done"
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    started = time.time()
    if not (directory / "best.pt").exists():
        run([sys.executable, str(SCRIPTS / "train.py"), "--config", str(config_path), "--out", str(directory),
             "--device", device], directory / "train.log")
    evaluate(directory, directory / "best.pt", device, baselines=False)
    return f"{name}: done in {(time.time() - started) / 60:.1f} min"


def derive(name: str, out: Path, device: str) -> str:
    directory = out / name
    if (directory / "report_test.json").exists():
        return f"{name}: already done"
    base = out / "baseline"
    directory.mkdir(parents=True, exist_ok=True)
    if name == "D7_single_selection":
        checkpoint = base / "best_single_selection.pt"
    else:
        state = torch.load(base / "best.pt", map_location="cpu", weights_only=False)
        weights = state["model"]
        if name == "D8_no_calibration":
            weights["death_scale"].fill_(1.0)
            weights["death_bias"].fill_(0.0)
        elif name == "D9_uniform_spawn":
            for key in [k for k in weights if k.startswith("spawn.")]:
                weights[key].zero_()
        checkpoint = directory / "best.pt"
        torch.save(state, checkpoint)
    evaluate(directory, checkpoint, device)
    return f"{name}: done"


def row(name: str, description: str, report: dict) -> str:
    one, death = report["one_step"], report["one_step"]["death"]
    roll = report["rollout_model"]
    values = [one["rmse_model"]["vx"], one["rmse_model"]["vz"], one["rmse_model"]["py"],
              roll["position_m"]["1s"], roll["position_m"]["5s"], roll["position_mean_m"], roll["view_deg"]["5s"],
              one["grounded_accuracy"], death["average_precision"], death["nll"],
              death["expected_per_episode"] / death["true_per_episode"],
              report["free_running_deaths"]["predicted_deaths_per_minute"], one["spawn"]["nll"]]
    formats = ["{:.3f}", "{:.3f}", "{:.4f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.2f}", "{:.4f}", "{:.3f}",
               "{:.5f}", "{:.2f}", "{:.2f}", "{:.3f}"]
    cells = [f.format(v) for f, v in zip(formats, values)]
    return f"| {name} | {description} | " + " | ".join(cells) + " |"


def summarize_exploratory(out: Path) -> None:
    header = ("| run | change | vx RMSE | vz RMSE | py RMSE | drift 1 s (m) | drift 5 s (m) | drift mean (m) | "
              "view 5 s (deg) | grounded acc | death AP | death NLL | expected/true deaths | "
              "free-run deaths/min | spawn NLL |")
    lines = ["# simple_fps_state ablations (test split, 11 episodes)", "",
             "One change from the v2 default per row. One-step RMSE in normalized units; drift from rollouts with "
             "recorded actions and the real deaths and spawns. Free-running deaths: true rate in the first row's "
             "report. v2_reference is the earlier v2 run with the same config (run-to-run noise).", "",
             header, "|" + "---|" * (header.count("|") - 1)]
    reports = {}
    candidates = [("v2_reference", "earlier v2 training run, same config", REPO / "checkpoints" / "simple_fps_v2")]
    candidates += [(name, description, out / name) for name, (description, _) in SUITE.items()]
    candidates += [(name, description, out / name) for name, description in DERIVED.items()]
    for name, description, directory in candidates:
        path = directory / "report_test.json"
        if path.exists():
            reports[name] = json.loads(path.read_text())
            lines.append(row(name, description, reports[name]))
        else:
            lines.append(f"| {name} | {description} | " + " | ".join(["-"] * 13) + " |")
    if reports:
        any_report = next(iter(reports.values()))
        lines += ["", f"True free-running deaths/min: {any_report['free_running_deaths']['true_deaths_per_minute']:.2f}; "
                  f"uniform spawn NLL {any_report['one_step']['spawn']['uniform_nll']:.3f}."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(reports, indent=2))
    print("\n".join(lines))


# column: (path in report_test.json, format) for the paper tables
COLUMNS = {
    "episode from frame 0: error first 5 s (m)": (("full_episode", "position_mean_m", "first 5 s"), "{:.3f}"),
    "episode from frame 0: error first 60 s (m)": (("full_episode", "position_mean_m", "first 60 s"), "{:.3f}"),
    "episode from frame 0: median error (m)": (("full_episode", "position_median_m"), "{:.3f}"),
    "episode from frame 0: frames > 1 m": (("full_episode", "fraction_over_1m"), "{:.3f}"),
    "episode from frame 0: player-episodes leaving the map (of 44)": (("full_episode", "player_episodes_left_map"),
                                                                      "{:.1f}"),
    "episode from frame 0: lives that split > 1 m": (("full_episode", "lives_split_fraction"), "{:.3f}"),
    "episode from frame 0: view error (deg)": (("full_episode", "view_mean_deg"), "{:.2f}"),
    "episode from frame 0: free-running deaths/min": (("full_episode", "free_running_deaths_per_minute"), "{:.2f}"),
    "vx RMSE": (("one_step", "rmse_model", "vx"), "{:.3f}"),
    "vz RMSE": (("one_step", "rmse_model", "vz"), "{:.3f}"),
    "py RMSE": (("one_step", "rmse_model", "py"), "{:.4f}"),
    "drift 1 s (m)": (("rollout_model", "position_m", "1s"), "{:.3f}"),
    "drift 5 s (m)": (("rollout_model", "position_m", "5s"), "{:.3f}"),
    "drift mean (m)": (("rollout_model", "position_mean_m"), "{:.3f}"),
    "view 5 s (deg)": (("rollout_model", "view_deg", "5s"), "{:.2f}"),
    "from frame 0: drift 1 s (m)": (("episode_start", "rollout_position_m", "1s"), "{:.3f}"),
    "from frame 0: drift 5 s (m)": (("episode_start", "rollout_position_m", "5s"), "{:.3f}"),
    "death AP": (("one_step", "death", "average_precision"), "{:.3f}"),
    "death NLL x1e3": (("one_step", "death", "nll"), "{:.3f}"),
    "expected/true deaths": (None, "{:.2f}"),
    "free-run deaths/min": (("free_running_deaths", "predicted_deaths_per_minute"), "{:.2f}"),
    "spawn NLL": (("one_step", "spawn", "nll"), "{:.3f}"),
}
TABLES = {
    "motion": ["episode from frame 0: error first 5 s (m)", "episode from frame 0: error first 60 s (m)",
               "episode from frame 0: median error (m)", "episode from frame 0: frames > 1 m",
               "episode from frame 0: lives that split > 1 m",
               "episode from frame 0: player-episodes leaving the map (of 44)", "episode from frame 0: view error (deg)"],
    "death": ["death AP", "death NLL x1e3", "expected/true deaths", "episode from frame 0: free-running deaths/min"],
}


# ---------------------------------------------------------------- the compact table for the paper
# One table per component of the state. Columns: (markdown header, LaTeX header, path into report_test.json,
# scale, format).


def _horizons(component: str, scale: float, fmt: str, median: bool = False) -> list:
    columns = [(label, tex, ("components", component, key), scale, fmt)
               for label, tex, key in (("1 s", r"1\,s", "1s"), ("5 s", r"5\,s", "5s"), ("60 s", r"60\,s", "60s"),
                                       ("full episode", "full episode", "episode"))]
    if median:
        columns.append(("full episode, median", "full ep.\\ median", ("components", component, "episode_median"),
                        scale, fmt))
    return columns


MOTION_GROUPS = ("", "Training", "Motion model")
# Captions: what is measured, in which units, and what the ablations show. The summary sentences quote the
# 2026-11-13 results (with map limits); revise them if the numbers change.
_SEEDS = r"Mean $\pm$ std over 3 seeds; each row is the final model with one change. "
_PROTOCOL = (r"The model is rolled out on its own predictions with the recorded actions and the real deaths and "
             r"spawn points, and a player counts while alive in both the prediction and the data. "
             r"1\,s, 5\,s, 60\,s: error at exactly that horizon, from 32 random starts per test episode; "
             r"full episode: averaged over all frames of every 10-minute test episode, rolled out from its first "
             r"frame. ")
PAPER_TABLES = [
    ("Position error (m)", "tab:ablation-position", MOTION_GROUPS, _horizons("position_m", 1, "{:.3f}", median=True),
     r"Position error: distance in metres between the predicted and the true position. " + _PROTOCOL
     + r"The full-episode median is also given, since a few long divergences dominate the mean. " + _SEEDS
     + r"The learned wall map matters most (full-episode error 2.72 vs.\ 0.72\,m). The summed-look view, rollout "
       r"training, the physics prior and the position correction matter more as the horizon grows: a learned "
       r"view is as good as the rule at 5\,s but 1.7\,m off at 60\,s. Fewer training episodes mainly hurt the "
       r"1--5\,s errors. Starting the rollout loss at step 0 is within seed variation of the final model."),
    ("Velocity error (m/s)", "tab:ablation-velocity", MOTION_GROUPS, _horizons("velocity_mps", 1, "{:.3f}"),
     r"Velocity error: norm of the difference between the predicted and the true velocity, in m/s; same "
     r"protocol as Table~\ref{tab:ablation-position}. " + _SEEDS
     + r"Without the wall map the error rises from 0.44--0.46 to 0.64--0.65\,m/s at every horizon. With a learned "
       r"view it grows with the horizon (0.75\,m/s over a full episode). One-step training, no physics prior and "
       r"no position correction add 0.04--0.12\,m/s."),
    ("View error (deg)", "tab:ablation-view", MOTION_GROUPS, _horizons("view_deg", 1, "{:.2f}"),
     r"View error: angle in degrees between the predicted and the true view direction, combining the wrapped "
     r"yaw difference and the pitch difference; same protocol as Table~\ref{tab:ablation-position}. " + _SEEDS
     + r"Integrating the look action makes the view exact in every variant that keeps the rule; a learned view "
       r"drifts by 0.4$^\circ$ after 1\,s and 24$^\circ$ over a full episode."),
    ("Grounded-flag error (% of frames)", "tab:ablation-grounded", MOTION_GROUPS,
     _horizons("grounded_error", 100, "{:.2f}"),
     r"Grounded-flag error: percentage of frames on which the predicted grounded flag is wrong; same protocol as "
     r"Table~\ref{tab:ablation-position}. " + _SEEDS
     + r"It stays between 0.5 and 1.1\,\% for every variant; removing the position correction raises it most."),
    ("Deaths", "tab:ablation-deaths", ("", "Training", "Hit model"), [
        ("death AP ↑", r"AP $\uparrow$", ("one_step", "death", "average_precision"), 1, "{:.3f}"),
        ("death NLL ×10³ ↓", r"NLL$\times$10$^3$ $\downarrow$", ("one_step", "death", "nll"), 1e3, "{:.2f}"),
        ("expected / true deaths", "expected / true", ("one_step", "death", "expected_over_true"), 1, "{:.2f}"),
        ("dead-flag error, one step (% of frames) ↓", r"dead flag (\%) $\downarrow$",
         ("formatted_one_step", "all", "mse_per_column", "dead"), 100, "{:.3f}"),
        ("free-running deaths/min, 5 s (true 11.7)", r"free-running / min",
         ("free_running_deaths", "predicted_deaths_per_minute"), 1, "{:.2f}"),
     ],
     r"Death prediction. AP: average precision of the predicted death probability one frame ahead on real "
     r"states (deaths occur on 0.25\,\% of living player-frames). NLL: binary cross-entropy per living "
     r"player-frame, $\times 10^3$. Expected/true: summed predicted probability over the number of true deaths. "
     r"Dead flag: percentage of frames on which the dead entry of the predicted state is wrong one step ahead "
     r"(a death is predicted when $p > 0.5$). Free-running: deaths per minute when the model samples its own "
     r"deaths and spawn points in 5\,s rollouts (16 random starts per test episode); the true rate is 11.7. "
     r"Replayed shots were aimed at the recorded positions and miss once the prediction drifts, so this count "
     r"is below the true rate for every variant. " + _SEEDS
     + r"Hitbox geometry and the fire cooldown carry most of the hit model (AP 0.74 and 0.79 without them, vs.\ "
       r"0.88); line of sight adds a little (0.87), and a learned map in place of the geometric features fails "
       r"(0.48). Every variant is calibrated (expected/true 0.99--1.03), and the training choices leave the "
       r"one-step death metrics unchanged."),
]
PAPER_ROWS = [
    ("", [("final", "Final model")]),
    ("Training", [("rollout_from_step_0", "Rollout loss from step 0 (not 12k)"),
                  ("no_rollout_training", "No rollout loss (one-step only)"),
                  ("train_22_episodes", "22 training episodes (of 44)"),
                  ("train_11_episodes", "11 training episodes (of 44)")]),
    ("Motion model", [("no_physics_prior", "No physics prior"),
                      ("no_position_correction", "No position correction"),
                      ("learned_view", "Learned view (not summed look)"),
                      ("no_motion_map", "No learned wall map"),
                      ("no_other_players", "No other players")]),
    ("Hit model", [("no_hitbox_geometry", "No hitbox geometry"),
                   ("no_fire_cooldown", "No fire cooldown"),
                   ("no_line_of_sight", "No line of sight"),
                   ("learned_map_not_features", "Learned map instead of hit features"),
                   ("no_hit_regularisation", "No hit dropout / weight decay")]),
]


def paper_table(reports: dict, columns: list, groups: tuple, header: str = "", caption: str = "",
                label: str = "") -> tuple[list[str], str]:
    """An ablation table (mean ± std over seeds) as markdown lines and as a LaTeX (booktabs) table.

    Only the row groups in `groups` are shown. `header` is an optional LaTeX row above the column names.
    With a caption, the LaTeX tabular is wrapped in a table environment.
    """
    def lookup(report: dict, path: tuple):
        if path[-1] == "expected_over_true":
            death = report["one_step"]["death"]
            return death["expected_per_episode"] / death["true_per_episode"]
        for key in path:
            report = report.get(key, {}) if isinstance(report, dict) else {}
        return report

    def value(name: str, path: tuple, scale: float, fmt: str, sep: str) -> str:
        values = []
        for report in reports.get(name, []):
            found = lookup(report, path)
            if isinstance(found, (int, float)):
                values.append(found * scale)
        if not values:
            return "–"
        text = fmt.format(statistics.mean(values))
        return text + (f"{sep}{fmt.format(statistics.stdev(values))}" if len(values) > 1 else "")

    md = ["| | " + " | ".join(c[0] for c in columns) + " |", "|---" + "|---" * len(columns) + "|"]
    tex = [r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule"] + ([header] if header else []) + \
          [" & " + " & ".join(c[1] for c in columns) + r" \\", r"\midrule"]
    for group, rows in [(g, r) for g, r in PAPER_ROWS if g in groups]:
        if group:
            md.append(f"| ***{group}*** |" + " |" * len(columns))
            tex += [r"\midrule", rf"\multicolumn{{{len(columns) + 1}}}{{l}}{{\textit{{{group}}}}} \\"]
        for name, row_label in rows:
            md.append(f"| {row_label} | " + " | ".join(value(name, *c[2:], " ± ") for c in columns) + " |")
            cells = [value(name, *c[2:], r" $\pm$ ") for c in columns]
            tex.append((r"\quad " if group else "") + row_label + " & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        tex = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}"] \
            + ([rf"\label{{{label}}}"] if label else []) + tex + [r"\end{table}"]
    return md, "\n".join(tex) + "\n"


def metric(report: dict, column: str) -> float:
    path = COLUMNS[column][0]
    if path is None:
        death = report["one_step"]["death"]
        return death["expected_per_episode"] / death["true_per_episode"]
    value = report
    for key in path:
        value = value[key]
    return value * 1e3 if column == "death NLL x1e3" else value


def summarize_paper(out: Path) -> None:
    stats, reports = {}, {}
    for name in PAPER:
        found = [json.loads(path.read_text()) for seed in PAPER_SEEDS
                 if (path := out / name / f"seed{seed}" / "report_test.json").exists()]
        reports[name] = found
        stats[name] = {}
        for column in COLUMNS if found else []:
            if COLUMNS[column][0] and any(COLUMNS[column][0][0] not in r for r in found):
                continue                                      # reports written before this metric existed
            values = [metric(r, column) for r in found]
            stats[name][column] = (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0,
                                   len(values))

    def stale(name: str) -> bool:
        """True if any seed was trained with a config other than the current default plus the override."""
        for seed in PAPER_SEEDS:
            path = out / name / f"seed{seed}" / "config.yaml"
            if path.exists():
                saved = yaml.safe_load(path.read_text())
                expected = merged_config(DEFAULT_CONFIG, PAPER[name][2], None, seed)
                saved["train"].pop("steps", None), expected["train"].pop("steps", None)
                if saved != expected:
                    return True
        return False

    stale_runs = {name for name in PAPER if reports[name] and stale(name)}

    def cell(name: str, column: str) -> str:
        if column not in stats[name]:
            return "-"
        mean, std, n = stats[name][column]
        fmt = COLUMNS[column][1]
        return fmt.format(mean) + (f" ± {fmt.format(std)}" if n > 1 else "")

    def table(names: list[str], columns: list[str]) -> list[str]:
        rows = ["| run | change | seeds | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 3)]
        for name in names:
            marker = " †" if name in stale_runs else ""
            rows.append(f"| {name}{marker} | {PAPER[name][1]} | {len(reports[name])} | "
                        + " | ".join(cell(name, c) for c in columns) + " |")
        return rows

    lines = ["# simple_fps_state paper ablations (test split, 11 episodes)", "",
             f"Mean ± std over seeds {list(PAPER_SEEDS)}. Each row is the final model (configs/default.yaml) with "
             "one change. One table per component of the state; LaTeX versions of all of them are in "
             "paper_tables.tex.", "",
             "- **Position, velocity, view, grounded flag**: the model rolls out on its own predictions with the "
             "recorded actions and the real deaths and spawn points, so deaths do not enter these errors; a player "
             "counts while alive in both. 1 s / 5 s / 60 s: error at exactly that horizon, from 32 random starts "
             "per test episode. Full episode: every test episode (10 min) rolled out from frame 0 (window padded "
             "with the first state), averaged over all frames; for position also the median, since a few "
             "long divergences dominate the mean. Predicted positions are held inside the map (map limits).",
             "- **Deaths**: AP, NLL and expected/true score the predicted death probability one step ahead on real "
             "states. Dead-flag error: how often the dead entry of `predict_formatted`'s output (argmax: dies when "
             "p > 0.5) is wrong one step ahead. Free-running: deaths per minute when the model samples its own "
             "deaths and spawn points in 5 s rollouts (16 random starts per test episode); replayed shots miss once "
             "positions drift, so it undercounts for every variant (compare rows). The whole-episode free-running "
             "count is left out of the tables: after the first sampled death and random respawn the recorded actions "
             "no longer match the player's position, so it measures replay mismatch more than the hit model.",
             "- rx, rz and is_pov are exact by construction and the relative position is derived from position; "
             "the spawn choice is uniform in every variant (spawn NLL 2.079 = uniform).", ""]
    tex = []
    for title, label, groups, columns, caption in PAPER_TABLES:
        table_md, table_tex = paper_table(reports, columns, groups, caption=caption, label=label)
        lines += [f"## {title}", ""] + table_md + [""]
        tex += [f"% {title}", table_tex]
    (out / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    lines += ["## Reference: every metric", ""] + table(list(PAPER), list(COLUMNS))
    if stale_runs:
        lines += ["", "† Trained against the previous default (rollout loss from step 12k), not the current one; "
                  "compare with the rollout_from_step_12k row until rerun."]
    any_report = next((found[0] for found in reports.values() if found), None)
    if any_report:
        lines += ["", f"True free-running deaths/min: {any_report['free_running_deaths']['true_deaths_per_minute']:.2f}; "
                  f"uniform spawn NLL {any_report['one_step']['spawn']['uniform_nll']:.3f}."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(
        {name: {c: {"mean": m, "std": sd, "seeds": n} for c, (m, sd, n) in values.items()}
         for name, values in stats.items()}, indent=2))
    text = "\n".join(lines)                                  # the console may not be UTF-8 (Windows cp1252)
    print(text.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=["paper", "exploratory"], default="paper")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="paper suite: subset of the seeds")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--steps", type=int, default=None, help="override training steps (smoke tests)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    paper = args.suite == "paper"
    if args.out is None:
        args.out = REPO / "checkpoints" / ("simple_fps_paper_ablations" if paper else "simple_fps_ablations")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        runs = PAPER if paper else SUITE
        names = args.only or list(runs) + ([] if paper else list(DERIVED))
        unknown = set(names) - set(runs) - (set() if paper else set(DERIVED))
        if unknown:
            raise SystemExit(f"unknown runs: {sorted(unknown)}")
        derived = []
        if paper:
            # seed-major order: every row has seed 0 before any row gets seed 1
            jobs = [(f"{name}/seed{seed}", args.out / name / f"seed{seed}",
                     merged_config(DEFAULT_CONFIG, PAPER[name][2], args.steps, seed))
                    for seed in (args.seeds if args.seeds is not None else PAPER_SEEDS) for name in names]
        else:
            trained = [n for n in names if n in SUITE]
            derived = [n for n in names if n in DERIVED]
            if derived and "baseline" not in trained and not (args.out / "baseline" / "best.pt").exists():
                trained.insert(0, "baseline")
            # baseline first so the derived variants can start as soon as it is done
            trained.sort(key=lambda n: n != "baseline")
            jobs = [(n, args.out / n, merged_config(V2_CONFIG, SUITE[n][1], args.steps)) for n in trained]
        with ThreadPoolExecutor(args.parallel) as pool:
            futures = {label: pool.submit(train_and_evaluate, label, directory, config, args.device)
                       for label, directory, config in jobs}
            if derived:
                futures["baseline"].result()
                for name in derived:
                    futures[name] = pool.submit(derive, name, args.out, args.device)
            for label, future in futures.items():
                try:
                    print(future.result(), flush=True)
                except Exception as error:      # keep the other runs going
                    print(f"{label}: FAILED: {error}", flush=True)
    (summarize_paper if paper else summarize_exploratory)(args.out)


if __name__ == "__main__":
    main()
