"""Train the simple-FPS next-state model.

python simple_fps_state/scripts/train.py --out checkpoints/simple_fps_v2 [--config ...] [--wandb-project NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simple_fps_state.data import Normalization, gather, load_split, sample_starts, split_validation
from simple_fps_state.evaluation import episode_start_metrics, one_step_metrics, rollout_metrics
from simple_fps_state.losses import rollout_loss, teacher_forced_loss
from simple_fps_state.model import SimpleFPSStateModel
from simple_fps_state.training import (DEFAULT_CONFIG, EVENT_PREFIXES, calibrate_death, estimate_residual_std,
                                      load_config, save_checkpoint, set_occupancy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/simple_fps_v2"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.data_root is not None:
        config["data"]["root"] = str(args.data_root)
    if args.steps is not None:
        config["train"]["steps"] = args.steps
    train_cfg, loss_weights, eval_cfg = config["train"], config["loss"], config["eval"]
    device = torch.device(args.device)
    torch.manual_seed(train_cfg["seed"])
    args.out.mkdir(parents=True, exist_ok=True)

    root = Path(config["data"]["root"])
    norm = Normalization.load(root).to(device)
    train_eps, val_eps = split_validation(load_split(root, "train"), config["data"]["val_episodes"])
    excluded = set(config["data"].get("exclude", []))             # held-out episodes (e.g. whole opening groups)
    if excluded:
        train_eps = train_eps.subset([i for i, n in enumerate(train_eps.names) if n not in excluded])
        val_eps = val_eps.subset([i for i, n in enumerate(val_eps.names) if n not in excluded])
    if config["data"].get("train_episodes"):                      # data-size ablation: first N episodes
        train_eps = train_eps.subset(list(range(config["data"]["train_episodes"])))
    train_eps, val_eps = train_eps.to(device), val_eps.to(device)
    print(f"train {len(train_eps.names)} episodes, val {len(val_eps.names)} ({', '.join(val_eps.names)})")

    model = SimpleFPSStateModel(**config["model"]).to(device)
    set_occupancy(model, train_eps)
    print(f"occupancy: {float(model.hit.occupancy.mean()):.3f} of the map is open floor")
    velocity_std, position_std, view_std = estimate_residual_std(model, train_eps)
    model.set_residual_std(velocity_std, position_std, view_std)
    print(f"residual std: velocity {velocity_std.tolist()} position {position_std.tolist()}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    hit_params = list(model.hit.parameters())
    hit_ids = {id(p) for p in hit_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in hit_ids], "weight_decay": train_cfg["weight_decay"]},
              {"params": hit_params, "weight_decay": train_cfg.get("hit_weight_decay", train_cfg["weight_decay"])}]
    optimizer = torch.optim.AdamW(groups, lr=train_cfg["lr"])
    total, warmup = train_cfg["steps"], train_cfg["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))

    run = None
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.run_name, config=config, job_type="train")

    generator = torch.Generator(device=device).manual_seed(train_cfg["seed"])
    window, horizon = config["model"]["window"], train_cfg["rollout_horizon"]
    best, best_death, history = math.inf, math.inf, []
    snapshot = lambda events: {k: v.detach().clone() for k, v in model.state_dict().items()
                               if k.startswith(EVENT_PREFIXES) == events}
    best_motion, best_events, chosen = snapshot(False), snapshot(True), {"motion": 0, "events": 0}
    events_at_motion_step = best_events          # for the "single checkpoint selection" ablation
    started = time.time()
    for step in range(1, total + 1):
        model.train()
        start_fraction = train_cfg.get("start_fraction", 0.0)
        e, t = sample_starts(train_eps, train_cfg["batch_size"], window, 1, generator, start_fraction)
        loss, terms = teacher_forced_loss(model, gather(train_eps, e, t, window, 1), loss_weights)
        if step > train_cfg["rollout_start"]:
            e, t = sample_starts(train_eps, train_cfg["rollout_batch_size"], window, horizon, generator,
                                 start_fraction)
            extra, rollout_terms = rollout_loss(model, gather(train_eps, e, t, window, horizon), horizon, loss_weights)
            loss, terms = loss + extra, {**terms, **rollout_terms}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        if step % train_cfg["log_every"] == 0:
            values = {name: float(value) for name, value in terms.items()}
            print(f"step {step:6d} loss {float(loss):.4f} " + " ".join(f"{k} {v:.4f}" for k, v in values.items())
                  + f" | {(time.time() - started) / step * 1000:.0f} ms/step", flush=True)
            if run:
                run.log({"train/loss": float(loss), **{f"train/{k}": v for k, v in values.items()},
                         "lr": scheduler.get_last_lr()[0]}, step=step)

        if step % train_cfg["eval_every"] == 0 or step == total:
            one_step = one_step_metrics(model, val_eps, norm, stride=eval_cfg["val_stride"])
            drift = rollout_metrics(model, val_eps, eval_cfg["rollout_starts_per_episode"], eval_cfg["rollout_horizon"])
            start = episode_start_metrics(model, val_eps, eval_cfg["rollout_horizon"])
            record = {"step": step, "one_step": one_step, "rollout": drift, "episode_start": start}
            history.append(record)
            score, death_nll = drift["position_mean_m"], one_step["death"]["nll"]
            print(f"[val {step}] drift mean {score:.3f} m, 1 s {drift['position_m']['1s']:.3f}, "
                  f"5 s {drift['position_m']['5s']:.3f} | death AP {one_step['death']['average_precision']:.3f} "
                  f"NLL {death_nll:.5f} expected/true per ep {one_step['death']['expected_per_episode']:.1f}/"
                  f"{one_step['death']['true_per_episode']:.1f} | from frame 0: 1 s "
                  f"{start['rollout_position_m']['1s']:.3f}, 5 s {start['rollout_position_m']['5s']:.3f}", flush=True)
            if run:
                run.log({"val/drift_mean_m": score, "val/drift_1s_m": drift["position_m"]["1s"],
                         "val/drift_5s_m": drift["position_m"]["5s"],
                         "val/death_ap": one_step["death"]["average_precision"], "val/death_nll": death_nll,
                         **{f"val/rmse_{k}": v for k, v in one_step["rmse_model"].items()}}, step=step)
            save_checkpoint(args.out / "last.pt", model, optimizer, scheduler, step, config, norm, record)
            if score < best:
                best, best_motion, chosen["motion"] = score, snapshot(False), step
                events_at_motion_step = snapshot(True)
            if death_nll < best_death:
                best_death, best_events, chosen["events"] = death_nll, snapshot(True), step
            (args.out / "val_history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {(time.time() - started) / 60:.1f} min; best val drift mean {best:.3f} m (step {chosen['motion']}), "
          f"best val death NLL {best_death:.5f} (step {chosen['events']})")

    # selection "single": every weight from the step with the lowest val drift (final model).
    # selection "separate" (v2): motion weights from that step, hit/spawn weights from the step with the
    # lowest val death NLL; they share no parameters. v2 also calibrates the death logit on val.
    separate = train_cfg.get("selection", "single") == "separate"
    if separate:
        # ablation reference: everything from the best-drift step, calibrated the same way
        model.load_state_dict({**best_motion, **events_at_motion_step})
        single = {"selected_steps": {"motion": chosen["motion"], "events": chosen["motion"]},
                  "calibration": calibrate_death(model, val_eps) if train_cfg.get("calibrate") else None}
        save_checkpoint(args.out / "best_single_selection.pt", model, None, None, chosen["motion"], config, norm,
                        single)
    else:
        chosen["events"] = chosen["motion"]
    model.load_state_dict({**best_motion, **(best_events if separate else events_at_motion_step)})
    calibration = None
    if train_cfg.get("calibrate"):
        calibration = calibrate_death(model, val_eps)
        print(f"death calibration on val: scale {calibration['scale']:.3f} bias {calibration['bias']:+.3f}, "
              f"NLL {calibration['nll_before']:.5f} -> {calibration['nll_after']:.5f}, expected deaths "
              f"{calibration['expected_before']:.0f} -> {calibration['expected_after']:.0f} "
              f"(true {calibration['true']:.0f})")
    one_step = one_step_metrics(model, val_eps, norm, stride=eval_cfg["val_stride"])
    record = {"selected_steps": chosen, "calibration": calibration, "one_step": one_step,
              "rollout": rollout_metrics(model, val_eps, eval_cfg["rollout_starts_per_episode"], eval_cfg["rollout_horizon"])}
    save_checkpoint(args.out / "best.pt", model, None, None, max(chosen.values()), config, norm, record)
    print(f"wrote {args.out / 'best.pt'}: val death AP {one_step['death']['average_precision']:.3f}, "
          f"drift mean {record['rollout']['position_mean_m']:.3f} m")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
