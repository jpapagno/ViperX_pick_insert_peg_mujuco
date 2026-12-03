"""Run matched demonstrator takeovers from the frozen VLA's live handoff state."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from filelock import FileLock

from src.paths import TRAIN_CONFIG
from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.demonstrator.demonstrator import demonstrator_commands
from src.demonstrator.environment import Environment
from src.insertion_learning.insertion_gate import InsertionGate
from src.insertion_learning.pipeline_worker import memory_guard
from src.vla_fine_tuning.policy import Policy
from src.episode_generation.randomization import sample_variation
from src.demonstrator.robot import ARM_JOINTS
from src.insertion_learning.run_oracle_feasibility import rollout, save_csv, summarize as summarize_oracle
from src.stress_testing.stress_test import journal
from src.vla_fine_tuning.train import ROOT, atomic_json, read_json, settings_from, timestamp


LABELS = {"D0": "Frozen VLA", "D1": "Full demonstrator takeover", "D2": "Bounded demonstrator residual",
          "D3": "Jacobian oracle (O2)"}
ORIGINAL_SOURCE_SHA = "7d78de47aea2cadcca0a9314328e3a40e924040630a5c127cbfa599b03ae6951"


class TakeoverPolicy:
    needs_state = True
    control_label = "Demo"

    def __init__(self, vla, env, scorer, gate_settings, variant):
        self.vla, self.env, self.score = vla, env, scorer
        self.gate = InsertionGate(gate_settings)
        self.bound = .03 if variant == "D2" else None
        self.actuators = [env.data.actuator(name) for name in ARM_JOINTS]
        self.limits = np.array([env.model.actuator(name).ctrlrange for name in ARM_JOINTS])
        self.tcp = env.data.site("tcp")
        self.reset()

    @property
    def needs_observation(self):
        return self.vla.needs_observation

    def reset(self):
        self.vla.reset()
        self.gate.reset()
        self.commands = None
        self.desired = None
        self.first_enabled_s = None
        self.last = {}

    def act(self, obs):
        base = self.vla.act(obs).astype(np.float64)
        state = obs["observation.state"]
        if self.commands is None and self.gate.update(state, base):
            self.first_enabled_s = float(self.env.data.time)
            self.commands = demonstrator_commands(self.env, self.score.target, insertion_only=True)
        active = self.commands is not None
        phase = "vla"
        desired = base[:6]
        if active:
            item = next(self.commands, None)
            if item is not None:
                action, phase = item
                self.desired = action[:6].copy()
            else:
                phase = "hold_last_demonstrator_command"
            if self.desired is not None:
                desired = self.desired
        required = desired - base[:6]
        limited = required if self.bound is None else np.clip(required, -self.bound, self.bound)
        command = np.r_[np.clip(base[:6] + limited, *self.limits.T), base[6]] if active else base
        applied = command[:6] - base[:6]
        assert self.bound is None or np.max(np.abs(applied)) <= self.bound + 1e-12
        assert command[6] == base[6]
        tip, hole = self.score.peg_tip, self.score.centers[self.score.target_idx]
        required_max = float(np.max(np.abs(required)))
        applied_max = float(np.max(np.abs(applied)))
        self.last = {"gate_enabled": active, "phase": phase, "pre_time_s": self.env.data.time,
                     "pre_force_N": self.env.interval_peak_contact_force_n,
                     "pre_xy_mm": np.linalg.norm(tip[:2] - hole[:2]) * 1000,
                     "pre_tilt_deg": np.degrees(np.arccos(np.clip(self.score.peg.xmat[8], -1, 1))),
                     "vla_action": base, "demonstrator_arm": desired.copy(),
                     "measured_arm_rad": state[:6].copy(), "command": command,
                     "required_residual_rad": required, "applied_residual_rad": applied,
                     "max_abs_required_residual_rad": required_max, "max_abs_applied_residual_rad": applied_max,
                     "hypothetical_exceeds_bound": required_max > .03 + 1e-10,
                     "saturated": bool(self.bound is not None and applied_max >= self.bound - 1e-6),
                     "residual_clipped": bool(np.any(limited != required)),
                     "joint_limit_clipped": bool(np.max(np.abs(applied - limited)) > 1e-10),
                     "vla_opposes_motion": bool(np.dot(base[:6] - state[:6], desired - state[:6]) < 0)}
        return command

    def diagnostics(self):
        executed = [float(actuator.ctrl[0]) for actuator in self.actuators] + [self.env.gripper_target]
        return {f"{key}_{i}": float(value) for key, values in (
            ("executed_action", executed), ("tcp_position_m", self.tcp.xpos),
            ("tcp_rotation_matrix", self.tcp.xmat.reshape(9)), ("peg_rotation_matrix", self.score.peg.xmat.reshape(9)),
        ) for i, value in enumerate(values)}

    def episode_diagnostics(self, active):
        count = len(active)
        beyond = sum(row["hypothetical_exceeds_bound"] for row in active)
        clipped = sum(row["residual_clipped"] for row in active)
        return {"required_beyond_003_steps": beyond, "residual_clipped_steps": clipped,
                "required_beyond_003_frequency": beyond / count if count else None,
                "max_required_residual_rad": max((row["max_abs_required_residual_rad"] for row in active), default=None)}


def matches_contract(saved, current, demonstrator_source):
    if saved == current:
        return True

    # Older runs fingerprinted the controller before its imports were qualified.
    source = demonstrator_source.replace(b"\r\n", b"\n")
    for module in (b"environment", b"ik", b"robot"):
        source = source.replace(b"from src.demonstrator." + module + b" import ",
                                b"from " + module + b" import ", 1)
    legacy = {
        **current,
        "provenance": current["provenance"].replace("src/episode_generation/recording.py", "src/recording.py"),
    }
    return any(saved == {**legacy, "shared_demonstrator_sha256": sha256(contents).hexdigest()}
               for contents in (source, source.replace(b"\n", b"\r\n")))


def reuse_rows(root, contract, study):
    base_folder = Path(study["state"]["contract"]["baseline"])
    archived = read_json(root / "oracle_comparison.json")
    if any(archived["contract"][key] != contract[key] for key in ("base", "horizon", "scenes", "gate")):
        raise ValueError("The archived O2 setup differs from the matched demonstrator experiment")
    cohort = {scene["scene_id"]: scene for scene in contract["scenes"]}
    expected = {key: sample_variation({"target_hole": spec["target_hole"],
                "peg_start": {"x_mm": spec["x_mm"], "y_mm": spec["y_mm"]}}, spec["seed"], root)[0]
                for key, spec in cohort.items()}
    result = {"D0": journal(base_folder), "D3": archived["episodes"]["O2"]}
    for name, rows in result.items():
        if len(rows) != 15 or {row["scene_id"] for row in rows} != set(cohort):
            raise ValueError(f"{name} does not contain the complete matched cohort")
        for row in rows:
            key = row["scene_id"]
            if (any(row.get(k) != v for k, v in cohort[key].items())
                    or row["scene_configuration"] != expected[key]
                    or row["execution_horizon"] != contract["horizon"]
                    or row["failure_mode"] == "execution_error"):
                raise ValueError(f"{name} does not match the evaluation contract for {key}")
            if name == "D0" and row["checkpoint_path"] != contract["base"]:
                raise ValueError(f"{name} did not use the frozen checkpoint")
            if name == "D3" and row["bound_rad"] != .03:
                raise ValueError(f"{name} used a different residual bound")
            row["variant"] = name
            row.setdefault("correct_hole_entry", row["max_insertion_depth_mm"] >= 2)
            row.setdefault("oracle_active_steps", 0)
            row.setdefault("saturated_steps", 0)
    return result


def summarize(name, rows, count):
    bound_name = {"D0": "O0", "D1": "O0", "D2": "O2", "D3": "O2"}[name]
    summary = summarize_oracle(bound_name, rows, count)
    valid = [row for row in rows if row["failure_mode"] != "execution_error"]
    steps = sum(row["oracle_active_steps"] for row in valid)
    summary.update(variant=name, label=LABELS[name],
                   scope=("frozen VLA" if name == "D0" else "privileged diagnostic; unrestricted arm commands"
                          if name == "D1" else "privileged diagnostic; assignment action bound"),
                   bound_rad=None if name == "D1" else summary["bound_rad"],
                   saturated_steps=sum(row["saturated_steps"] for row in valid) if valid else None,
                   saturation_frequency=None if name == "D1" else summary["saturation_frequency"],
                   required_beyond_003_frequency=(sum(row["required_beyond_003_steps"] for row in valid) / steps
                                                  if steps and name in ("D1", "D2") else None),
                   slip_count=sum(row["peg_slip"] for row in valid) if valid else None,
                   retained_grasps=sum(row["grasp_success"] and not row["peg_drop"] for row in valid) if valid else None)
    return summary


def make_plot(row, folder):
    import csv

    with Path(row["telemetry"]).open(newline="", encoding="utf-8") as stream:
        samples = [sample for sample in csv.DictReader(stream) if sample["gate_enabled"] == "True"]
    if not samples:
        return
    t = [float(sample["time_s"]) for sample in samples]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8.6, 7), layout="constrained")
    for key, axis, label, limit in (
            ("max_abs_required_residual_rad", axes[0], "Arm residual (rad)", .03),
            ("valid_depth_mm", axes[1], "Insertion depth (mm)", 20),
            ("xy_mm", axes[2], "Peg-to-hole XY (mm)", None),
            ("interval_peak_force_N", axes[3], "Contact force (N)", 15)):
        axis.plot(t, [float(sample[key]) for sample in samples], label="Required" if axis is axes[0] else None)
        axis.set_ylabel(label)
        if limit is not None:
            axis.axhline(limit, linestyle="--", linewidth=.8, color="firebrick")
    axes[0].plot(t, [float(sample["max_abs_applied_residual_rad"]) for sample in samples], label="Applied")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Episode time (s)")
    fig.suptitle(f"{row['variant']} · {row['scene_id']} · {row['failure_mode'] or 'compliant insertion'}")
    dest = folder / "plots" / f"{row['scene_id']}.png"
    dest.parent.mkdir(exist_ok=True)
    pending = dest.with_suffix(".tmp.png")
    fig.savefig(pending, dpi=130)
    plt.close(fig)
    pending.replace(dest)
    row["plot"] = str(dest)


def publish(root, out, contract, references, status, current=None):
    rows = {name: references[name] if name in references else journal(out / name) for name in LABELS}
    overall = [summarize(name, rows[name], 15) for name in LABELS]
    per_hole = [dict(summarize(name, [r for r in rows[name] if r["target_hole"] == hole], 5), hole=hole)
                for name in LABELS for hole in ("left", "middle", "right")]
    progress = {"status": status, "current": current, "pid": os.getpid(), "updated": timestamp(),
                "fresh_recorded": len(rows["D1"]) + len(rows["D2"]), "fresh_planned": 30,
                "reused_recorded": len(rows["D0"]) + len(rows["D3"])}
    atomic_json(out / "progress.json", progress)
    atomic_json(root / "demonstrator_oracle_comparison.json",
                {**progress, "contract": contract, "summary": overall, "per_hole": per_hole, "episodes": rows})
    save_csv(root / "demonstrator_oracle_comparison.csv",
             [{**row, "hole": "all"} for row in overall] + per_hole)
    header = ("| Variant | Scored | Grasp | Alignment | Entry ≥2 mm | Compliant ≥20 mm | Median max / final depth (mm) | "
              "Force violations | Peak force (N) | Drops | Slips | Saturation | Required >0.03 rad |")
    rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    text = ["# Demonstrator-based oracle comparison", "",
            f"**{status}** · {progress['fresh_recorded']}/30 new rollouts · 30 archived rollouts reused.",
            "D0 uses the complete archived horizon-five frozen-VLA cohort. D3 uses the completed matched O2 cohort. "
            "D1 and D2 keep live VLA gripper commands throughout. D1 is unrestricted in residual magnitude. "
            "D1's required-residual column measures how often D2's bound would have clipped its command. "
            "Both takeovers are privileged diagnostic controllers.",
            "The reused demonstrator reproduced the archived Part 2 training episode 000000 "
            "with identical per-step arm and gripper commands and simulator positions.",
            "", header, rule]

    def fmt(row, key, spec=".0%"):
        return "—" if row[key] is None else format(row[key], spec)

    def table_row(row):
        return "| " + " | ".join([
            row["variant"] + (" · " + row["hole"] if "hole" in row else " · " + row["label"]),
            f"{row['valid']}/{row['planned']}",
            *(fmt(row, k) for k in ("grasp_success", "alignment_success", "correct_hole_entry", "success")),
            f"{fmt(row, 'median_max_depth_mm', '.2f')} / {fmt(row, 'median_final_depth_mm', '.2f')}",
            fmt(row, "force_violations", "d"), fmt(row, "peak_force_N", ".2f"), fmt(row, "peg_drops", "d"),
            fmt(row, "slip_count", "d"), fmt(row, "saturation_frequency"), fmt(row, "required_beyond_003_frequency")
        ]) + " |"

    text.extend(map(table_row, overall))
    text.extend(["", "## Per-hole results", "", header, rule])
    text.extend(map(table_row, per_hole))
    text.extend(["", "## New rollouts", "", "| Variant and seed | Outcome | Retained | Max / final mm | Peak N | "
                 "Handoff XY mm / tilt ° | Files |", "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for name in ("D1", "D2"):
        for row in rows[name]:
            if row["failure_mode"] == "execution_error":
                text.append(f"| {name} {row['scene_id']} | execution error | — | — | — | — | — |")
                continue
            files = " · ".join(f"[{label}]({Path(row[key]).relative_to(root).as_posix()})"
                               for key, label in (("video", "MP4"), ("telemetry", "CSV"), ("plot", "Plot")) if row.get(key))
            text.append(f"| {name} {row['scene_id']} | {row['failure_mode'] or 'success'} | "
                        f"{'yes' if row['grasp_success'] and not row['peg_drop'] else 'no'} | "
                        f"{row['max_insertion_depth_mm']:.2f} / {row['final_insertion_depth_mm']:.2f} | "
                        f"{row['peak_contact_force_N']:.2f} | {fmt(row, 'gate_xy_mm', '.2f')} / "
                        f"{fmt(row, 'gate_tilt_deg', '.2f')} | {files} |")
    text.extend(["", "Failure counts · " + " · ".join(
        f"{row['variant']} " + (", ".join(f"{k} {v}" for k, v in row["failure_reasons"].items()) or "—")
        for row in overall), "", "## Matched interpretation", ""])
    d1, d2 = [{r["scene_id"]: r for r in rows[name] if r["failure_mode"] != "execution_error"}
              for name in ("D1", "D2")]
    paired = sorted(d1.keys() & d2.keys())
    only_full = [key for key in paired if d1[key]["success"] and not d2[key]["success"]]
    both = [key for key in paired if d1[key]["success"] and d2[key]["success"]]
    if paired:
        text.append(f"Across {len(paired)} paired takeovers, {len(only_full)} succeeded only with full control "
                    f"and {len(both)} succeeded with both controllers.")
    if only_full:
        evidence = ", ".join(f"{key} ({d1[key]['required_beyond_003_frequency']:.0%} hypothetical clipping in D1)"
                             for key in only_full)
        text.append(f"Successful D1 trajectories unavailable to D2 as exact commands · {evidence}. "
                    "This supports a residual-authority or VLA-command conflict for those cases.")
    if both:
        text.append("Paired compliant successes demonstrate that the demonstrator can insert under the assignment bound. "
                    "These cases do not identify why the learned controllers failed.")
    misses = [r for r in d1.values() if not r["success"]]
    if misses:
        gated = [r for r in misses if r["gate_activation_s"] is not None]
        text.append(f"D1 had {len(misses)} scored failures, with {len(gated)} gate activations and "
                    f"{sum(r['peg_slip'] for r in misses)} peg slips. The per-episode plots and handoff columns "
                    "distinguish pre-handoff failures, pose mismatch, force violations, and descent stalls.")
    jacobian = {r["scene_id"]: r for r in rows["D3"]}
    d2_only = [key for key in d2 if d2[key]["success"] and not jacobian[key]["success"]]
    d3_only = [key for key in d2 if jacobian[key]["success"] and not d2[key]["success"]]
    if d2:
        text.append(f"On {len(d2)} matched D2–D3 seeds, compliant successes unique to D2 and D3 were "
                    f"{len(d2_only)} and {len(d3_only)}, respectively.")
    atomic_text(root / "demonstrator_oracle_comparison.md", "\n".join(text) + "\n")


def run(root, out, settings):
    study = read_json(ROOT / "output/insertion_gated_residual/paused.json")
    source = study["state"]["contract"]
    contract = {key: source[key] for key in ("base", "horizon", "scenes")}
    demonstrator_source = (ROOT / "src/demonstrator/demonstrator.py").read_bytes()
    contract.update(gate=source["residual"]["gate"], original_demonstrator_sha256=ORIGINAL_SOURCE_SHA,
                    shared_demonstrator_sha256=sha256(demonstrator_source).hexdigest(),
                    provenance="src/episode_generation/recording.py:simulate → demonstrator.execute_trial → demonstrator_commands")
    references = reuse_rows(root, contract, study)
    manifest = out / "contract.json"
    if manifest.exists() and not matches_contract(read_json(manifest), contract, demonstrator_source):
        raise ValueError("Demonstrator or matched cohort changed after activation")
    atomic_json(manifest, contract)
    stopped = (out / "stop.request").exists
    publish(root, out, contract, references, "starting")
    torch.set_num_threads(2)
    with memory_guard(settings["allocator_limit_mib"], settings["experiment_limit_mib"], out) as check:
        vla = Policy(contract["base"], execution_horizon=contract["horizon"], final=False)
        vla.model.eval().requires_grad_(False)
        env = Environment()
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            for scene in sorted(contract["scenes"], key=lambda row: row["seed"]):
                for name in ("D1", "D2"):
                    folder = out / name
                    (folder / "episodes").mkdir(parents=True, exist_ok=True)
                    destination = folder / "episodes" / f"{scene['scene_id']}.json"
                    if destination.exists():
                        continue
                    if stopped():
                        publish(root, out, contract, references, "stopped")
                        return
                    current = {"variant": name, "scene_id": scene["scene_id"]}
                    publish(root, out, contract, references, "running", current)
                    print(f"{timestamp()} {name} {scene['scene_id']} started", flush=True)
                    check()
                    try:
                        row = rollout(vla, env, renderer, options, contract, scene, name, folder, stopped,
                                      make_policy=TakeoverPolicy)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except (ValueError, RuntimeError, FloatingPointError) as exc:
                        row = {**scene, "variant": name, "success": False, "failure_mode": "execution_error",
                               "error": f"{type(exc).__name__}: {exc}"}
                    if row is None:
                        publish(root, out, contract, references, "stopped")
                        return
                    if row["failure_mode"] != "execution_error":
                        make_plot(row, folder)
                    atomic_json(destination, row)
                    print(f"{timestamp()} {name} {scene['scene_id']} {row['failure_mode'] or 'success'} "
                          f"depth_mm={row.get('max_insertion_depth_mm')} {row.get('error', '')}", flush=True)
                    publish(root, out, contract, references, "running", current)
    publish(root, out, contract, references, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/part4_extended")
    root = parser.parse_args().output.resolve()
    out = root / "demonstrator_oracle"
    out.mkdir(parents=True, exist_ok=True)
    settings = settings_from(TRAIN_CONFIG)
    part3 = ROOT / settings["output"]
    sys.stdout = sys.stderr = (out / "demonstrator_oracle.log").open("a", encoding="utf-8", buffering=1)
    with FileLock(part3 / ".gpu-supervisor.lock", timeout=0), FileLock(part3 / ".gpu-worker.lock", timeout=0):
        run(root, out, settings)


if __name__ == "__main__":
    main()
