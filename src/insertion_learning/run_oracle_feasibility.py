"""Run resumable, matched closed-loop oracle diagnostics on frozen SmolVLA."""
import argparse
from collections import Counter
import csv
import io
import os
from pathlib import Path
import sys
from statistics import median
from time import monotonic

import mujoco
import numpy as np
import torch
from filelock import FileLock

from src.paths import TRAIN_CONFIG
from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.vla_fine_tuning.checkpoint_rollout import RolloutScore, VIDEO_STRIDE, render_video
from src.demonstrator.environment import Environment
from src.stress_testing.evaluate import learned_trial
from src.insertion_learning.oracle_residual import OraclePolicy
from src.insertion_learning.pipeline_worker import memory_guard
from src.vla_fine_tuning.policy import Policy
from src.episode_generation.randomization import sample_variation
from src.stress_testing.stress_test import journal
from src.vla_fine_tuning.train import ROOT, atomic_json, read_json, settings_from, timestamp


BOUNDS = {"O0": 0., "O1": .015, "O2": .030, "O3": .060, "O4": .100}
ORDER = ("O2", "O0", "O1", "O3", "O4")
FIELDS = ("variant", "bound_rad", "scope", "planned", "recorded", "valid", "grasp_success",
          "alignment_success", "correct_hole_entry", "success", "median_max_depth_mm",
          "median_final_depth_mm", "max_depth_mm", "peak_force_N", "force_violations", "peg_drops",
          "saturation_frequency", "failure_reasons")


def save_csv(path, rows):
    if not rows:
        return
    buffer = io.StringIO()
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def average(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else None


def maximum(rows, key):
    return max((row[key] for row in rows), default=None)


def summarize(name, episodes, count):
    valid = [row for row in episodes if row["failure_mode"] != "execution_error"]
    active = sum(row["oracle_active_steps"] for row in valid)
    return {
        "variant": name, "bound_rad": BOUNDS[name], "scope": "diagnostic bound" if BOUNDS[name] > .03 else (
            "frozen VLA" if name == "O0" else "assignment action bound; privileged oracle"),
        "planned": count, "recorded": len(episodes), "valid": len(valid),
        **{key: average(valid, key) for key in ("grasp_success", "alignment_success", "correct_hole_entry", "success")},
        "median_max_depth_mm": median(row["max_insertion_depth_mm"] for row in valid) if valid else None,
        "median_final_depth_mm": median(row["final_insertion_depth_mm"] for row in valid) if valid else None,
        "max_depth_mm": maximum(valid, "max_insertion_depth_mm"),
        "peak_force_N": maximum(valid, "peak_contact_force_N"),
        "force_violations": sum(row["force_limit_violation"] for row in valid) if valid else None,
        "peg_drops": sum(row["peg_drop"] for row in valid) if valid else None,
        "saturation_frequency": sum(row["saturated_steps"] for row in valid) / active if active else None,
        "failure_reasons": dict(Counter(row["failure_mode"] for row in episodes if row["failure_mode"])),
    }


def publish(root, out, contract, status, current=None):
    rows = {name: journal(out / name) for name in BOUNDS}
    count = len(contract["scenes"])
    groups = [summarize(name, rows[name], count) for name in BOUNDS]
    breakdown = {name: {hole: summarize(name, [r for r in rows[name] if r["target_hole"] == hole], 5)
                        for hole in ("left", "middle", "right")} for name in BOUNDS}
    completed = sum(len(group) for group in rows.values())
    progress = {"status": status, "current": current, "pid": os.getpid(),
                "episodes_recorded": completed, "episodes_planned": count * len(BOUNDS), "updated": timestamp()}
    atomic_json(out / "progress.json", progress)
    atomic_json(root / "oracle_comparison.json",
                {**progress, "contract": contract, "summary": groups, "by_hole": breakdown, "episodes": rows})
    save_csv(root / "oracle_comparison.csv",
             [{**dict.fromkeys(FIELDS), **row, "failure_reasons": str(row["failure_reasons"])} for row in groups])
    save_csv(out / "episode_results.csv",
             [{k: v for k, v in row.items() if k not in ("scene_configuration", "phase_counts")}
              for group in rows.values() for row in group])

    def metric(row, key, spec=".0%"):
        return "—" if row[key] is None else format(row[key], spec)

    report = ["# Closed-loop oracle feasibility", "",
              f"**{status}** · {completed}/{progress['episodes_planned']} episodes recorded.",
              "O2 runs first. O0 is a fresh no-correction baseline. O3 and O4 are diagnostic bounds "
              "above the assignment limit. All oracle cases use privileged feedback.",
              "The earlier local linearization is preserved in [Offline Jacobian feasibility](oracle_offline_comparison.md).",
              "", "| Variant | Bound (rad) | Scored / planned | Grasp | Alignment | Entry ≥2 mm | Compliant insertion | "
              "Median max / final depth (mm) | Deepest (mm) | Peak N | Force violations | Drops | Saturation | Failures |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in groups:
        values = [r["variant"], f"{r['bound_rad']:.3f}", f"{r['valid']}/{r['planned']}",
                  *(metric(r, key) for key in ("grasp_success", "alignment_success", "correct_hole_entry", "success")),
                  f"{metric(r, 'median_max_depth_mm', '.2f')} / {metric(r, 'median_final_depth_mm', '.2f')}",
                  metric(r, "max_depth_mm", ".2f"), metric(r, "peak_force_N", ".2f"),
                  metric(r, "force_violations", "d"), metric(r, "peg_drops", "d"), metric(r, "saturation_frequency"),
                  ", ".join(f"{key} {value}" for key, value in sorted(r["failure_reasons"].items())) or "—"]
        report.append("| " + " | ".join(values) + " |")
    report.extend(["", "## O2 failure diagnostics", "",
                   "The signals below describe logged failures. They do not establish that the ±0.030 rad bound is "
                   "infeasible independently of this controller. Saturation and disagreement are measured on active ticks.",
                   "", "| Episode | Failure | Gate s | XY at gate mm | Tilt at gate ° | Saturation | VLA opposed motion | "
                   "Median unmet XY / Z mm | Recovery ticks | Video |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for r in rows["O2"]:
        if r["success"] or r["failure_mode"] == "execution_error":
            continue
        relative = Path(r["video"]).relative_to(root).as_posix()
        report.append(f"| {r['scene_id']} | {r['failure_mode']} | {metric(r, 'gate_activation_s', '.2f')} | "
                      f"{metric(r, 'gate_xy_mm', '.2f')} | {metric(r, 'gate_tilt_deg', '.2f')} | "
                      f"{metric(r, 'residual_saturation_frequency')} | {metric(r, 'vla_opposition_frequency')} | "
                      f"{metric(r, 'median_unmet_xy_mm', '.2f')} / {metric(r, 'median_unmet_z_mm', '.2f')} | "
                      f"{r['phase_counts'].get('unload', 0) + r['phase_counts'].get('spiral', 0)} | "
                      f"[MP4]({relative}) |")
    o2 = [r for r in rows["O2"] if r["failure_mode"] != "execution_error"]
    failures = [r for r in o2 if not r["success"] and r["oracle_active_steps"]]
    if o2:
        successful = sum(row["success"] for row in o2)
        report.extend(["", f"O2 recorded {successful}/{len(o2)} compliant insertions so far. "
                       + ("At least one rollout demonstrated physical feasibility with this controller and bound."
                          if successful else "Physical feasibility at this bound has not been demonstrated.")])
    if failures:
        limited = sum(r["residual_saturation_frequency"] > .5 for r in failures)
        opposed = sum(r["vla_opposition_frequency"] > .5 for r in failures)
        force = sum(r["force_limit_violation"] for r in failures)
        report.append(f"Among {len(failures)} O2 failures with oracle activity, {limited} saturated on most active "
                      f"ticks, {opposed} saw opposing VLA motion on most active ticks, and {force} exceeded 15 N. "
                      "For low-force stalls with little saturation, inspect the measured XY and tilt at the rim "
                      "against the hole clearance and the controller's centering and recovery phases.")
    report.extend(["", "Each scored episode has a 50 Hz telemetry CSV and an annotated MP4 in its variant directory. "
                   "Depth and force use the existing assignment scorer and control-interval force peak."])
    atomic_text(root / "oracle_comparison.md", "\n".join(report) + "\n")


def rollout(vla, env, renderer, options, contract, spec, name, folder, stopped, *, make_policy=None):
    start = monotonic()
    scene, _ = sample_variation({"target_hole": spec["target_hole"],
                                 "peg_start": {"x_mm": spec["x_mm"], "y_mm": spec["y_mm"]}}, spec["seed"], folder)
    env.reset(scene)
    scorer = RolloutScore(env, spec["target_hole"])
    env.on_step = scorer.update
    policy = (make_policy(vla, env, scorer, contract["gate"], name) if make_policy else
              OraclePolicy(vla, env, scorer, contract["gate"], BOUNDS[name]))
    torch.manual_seed(spec["seed"])
    ticks = []
    trace = [(0, env.data.qpos.copy(), 0., 0., 0., 0., False)]
    prior_time = 0.
    time_resets = 0

    def capture(replan, elapsed):
        nonlocal prior_time, time_resets
        step = len(ticks) + 1
        actual_time = float(env.data.time)
        time_resets += int(actual_time < prior_time)
        prior_time = actual_time
        sample = {"tick": step, "time_s": actual_time, "replan": replan, "action_wall_s": elapsed}
        for key, value in policy.last.items():
            if isinstance(value, np.ndarray):
                sample.update({f"{key}_{i}": x for i, x in enumerate(value.tolist())})
            else:
                sample[key] = value
        if make_policy:
            sample.update(policy.diagnostics())
        hole = scorer.centers[scorer.target_idx]
        sample.update(valid_depth_mm=scorer.final_depth * 1000,
                      max_valid_depth_mm=scorer.depths[scorer.target_idx] * 1000,
                      interval_peak_force_N=env.interval_peak_contact_force_n,
                      peak_force_N=env.peak_contact_force_n,
                      xy_mm=np.linalg.norm(scorer.peg_tip[:2] - hole[:2]) * 1000,
                      tilt_deg=np.degrees(np.arccos(np.clip(scorer.peg.xmat[8], -1, 1))),
                      peg_tip_x_m=scorer.peg_tip[0], peg_tip_y_m=scorer.peg_tip[1], peg_tip_z_m=scorer.peg_tip[2],
                      hole_x_m=hole[0], hole_y_m=hole[1], hole_z_m=hole[2])
        ticks.append(sample)
        if step % VIDEO_STRIDE == 0 or env.force_limit_exceeded:
            trace.append((step, env.data.qpos.copy(), sample["valid_depth_mm"], sample["interval_peak_force_N"],
                          sample["xy_mm"], sample["tilt_deg"], sample["gate_enabled"] and name != "O0"))

    total = learned_trial(env, policy, spec["instruction"], renderer, options, on_action=capture,
                          should_continue=lambda: not stopped() and monotonic() - start < 420, stop_on_force=True)
    if total is None:
        if stopped():
            return None
        raise RuntimeError("Episode exceeded 420 seconds of wall time")
    if trace[-1][0] != total:
        t = ticks[-1]
        trace.append((total, env.data.qpos.copy(), t["valid_depth_mm"], t["interval_peak_force_N"],
                      t["xy_mm"], t["tilt_deg"], t["gate_enabled"] and name != "O0"))

    score = scorer.result()
    active = [sample for sample in ticks if sample["phase"] != "vla"]
    gate = next((sample for sample in ticks if sample["gate_enabled"]), None)
    saturated = sum(sample["saturated"] for sample in active)
    ident = spec["scene_id"]
    telemetry = folder / "telemetry" / f"{ident}.csv"
    telemetry.parent.mkdir(exist_ok=True)
    save_csv(telemetry, ticks)
    row = {**spec, **score, "variant": name, "bound_rad": policy.bound, "checkpoint": name,
           "execution_horizon": contract["horizon"], "scene_configuration": scene,
           "control_label": getattr(policy, "control_label", "Oracle"),
           "correct_hole_entry": score["max_insertion_depth_mm"] >= 2,
           "timesteps": total, "simulation_time_resets": time_resets, "gate_activation_s": policy.first_enabled_s,
           "gate_xy_mm": gate["pre_xy_mm"] if gate else None, "gate_tilt_deg": gate["pre_tilt_deg"] if gate else None,
           "oracle_active_steps": len(active), "saturated_steps": saturated,
           "residual_saturation_frequency": saturated / len(active) if active else None,
           "vla_opposition_frequency": average(active, "vla_opposes_motion"),
           **{key: median([t[column] for t in active if column in t]) if active and column in active[0] else None
              for key, column in (("median_unmet_xy_mm", "unreachable_xy_mm"),
                                  ("median_unmet_z_mm", "unreachable_z_mm"),
                                  ("median_unmet_orientation_deg", "unreachable_orientation_deg"))},
           "phase_counts": dict(Counter(t["phase"] for t in ticks)),
           "telemetry": str(telemetry), "rollout_wall_seconds": monotonic() - start}
    render_start = monotonic()
    video = render_video(env, renderer, options, folder / "videos", row, trace, lambda: not stopped())
    if video is None:
        return None
    row.update(video=video, render_wall_seconds=monotonic() - render_start)
    if make_policy:
        row.update(policy.episode_diagnostics(active))
    return row


def run(root, settings):
    out = root / "oracle"
    offline = root / "oracle_offline_comparison.md"
    original = root / "oracle_comparison.md"
    if not offline.exists() and original.exists() and not (out / "contract.json").exists():
        atomic_text(offline, original.read_text(encoding="utf-8"))
    study = read_json(root / "experiment_progress.json")
    assignment = read_json(ROOT / "output/insertion_gated_residual/paused.json")["state"]["contract"]
    contract = {key: assignment[key] for key in ("base", "horizon", "scenes")}
    contract.update(gate=assignment["residual"]["gate"], bounds=BOUNDS, order=ORDER)
    if (len(contract["scenes"]) != 15 or contract["scenes"] != study["final_cohort"]
            or Counter(row["target_hole"] for row in contract["scenes"]) != {"left": 5, "middle": 5, "right": 5}):
        raise ValueError("Oracle study requires the same 15 matched episodes")
    manifest = out / "contract.json"
    if manifest.exists():
        if read_json(manifest) != {**contract, "order": list(ORDER)}:
            raise ValueError("Oracle cohort or settings changed; use a fresh results directory")
    else:
        atomic_json(manifest, contract)
    stopped = (out / "stop.request").exists
    if all(len(journal(out / name)) == len(contract["scenes"]) for name in ORDER):
        publish(root, out, contract, "complete")
        return

    torch.set_num_threads(2)
    publish(root, out, contract, "starting")
    with memory_guard(settings["allocator_limit_mib"], settings["experiment_limit_mib"], out) as check:
        vla = Policy(contract["base"], execution_horizon=contract["horizon"], final=False)
        vla.model.eval().requires_grad_(False)
        env = Environment()
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            for name in ORDER:
                folder = out / name
                (folder / "episodes").mkdir(parents=True, exist_ok=True)
                # Visit one seed from each hole before the next replicate.
                for spec in sorted(contract["scenes"], key=lambda row: row["seed"]):
                    path = folder / "episodes" / f"{spec['scene_id']}.json"
                    if path.exists():
                        continue
                    if stopped():
                        publish(root, out, contract, "stopped")
                        return
                    current = {"variant": name, "scene_id": spec["scene_id"]}
                    atomic_json(out / "current_episode.json", {**current, "started_at": timestamp()})
                    print(f"{timestamp()} {name} {spec['scene_id']} started", flush=True)
                    check()
                    try:
                        row = rollout(vla, env, renderer, options, contract, spec, name, folder, stopped)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except (ValueError, RuntimeError, FloatingPointError) as exc:
                        row = {**spec, "variant": name, "failure_mode": "execution_error", "success": False,
                               "error": f"{type(exc).__name__}: {exc}"}
                    if row is None:
                        publish(root, out, contract, "stopped")
                        return
                    atomic_json(path, row)
                    publish(root, out, contract, "running", current)
                    print(f"{timestamp()} {name} {spec['scene_id']} {row['failure_mode'] or 'success'} "
                          f"depth_mm={row.get('max_insertion_depth_mm')} {row.get('error', '')}", flush=True)
        invalid = sum(row["failure_mode"] == "execution_error" for name in ORDER for row in journal(out / name))
        publish(root, out, contract, "complete with execution errors" if invalid else "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/part4_extended")
    args = parser.parse_args()
    root = args.output.resolve()
    out = root / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    settings = settings_from(TRAIN_CONFIG)
    part3 = ROOT / settings["output"]
    sys.stdout = sys.stderr = (out / "oracle.log").open("a", encoding="utf-8", buffering=1)
    try:
        with FileLock(part3 / ".gpu-supervisor.lock", timeout=0), FileLock(part3 / ".gpu-worker.lock", timeout=0):
            run(root, settings)
    except Exception as exc:
        path = out / "progress.json"
        state = read_json(path) if path.exists() else {}
        atomic_json(path, {**state, "status": "failed", "error": str(exc), "updated": timestamp()})
        raise


if __name__ == "__main__":
    main()
