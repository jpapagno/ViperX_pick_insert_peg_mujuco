"""Run the Part 4 smoke test, training, and matched evaluations on the shared GPU ledger."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys

from filelock import FileLock
import yaml

from src.paths import PART4_CONFIG_DIR, PIPELINE_CONFIG
from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.vla_fine_tuning.evaluate_checkpoints import compose_scenes
from src.insertion_learning.pipeline_metrics import compare, metrics
from src.episode_generation.randomization import sample_variation
from src.insertion_learning.run_pipeline import normalize_pipeline_config, residual_remaining
from src.stress_testing.stress_test import journal
from src.vla_fine_tuning.train import Ledger, ROOT, atomic_json, read_json, settings_from, supervise


def rank(summary):
    return (summary["success"], -summary["force_violations"], summary.get("entry_2mm", summary["insertion"]),
            summary["alignment"], summary["depth_mm"], -summary["p90_force_N"], summary["grasp"])


def matched_metrics(rows):
    summary = metrics(rows)
    if summary is None:
        return None
    summary["entry_2mm"] = sum(row["max_insertion_depth_mm"] >= 2 for row in rows) / len(rows)
    if "rl_active_steps" in rows[0]:
        times = [row["gate_activation_s"] for row in rows if row["gate_activation_s"] is not None]
        summary["gate_activated_episodes"] = len(times)
        summary["gate_activation_s"] = [min(times), max(times)] if times else []
        summary["premature_gate_episodes"] = sum(bool(row["premature_gate_activations_s"]) for row in rows)
    return summary


def run(args, config, settings, ledger):
    output = args.output
    state_path = output / "state.json"
    prior = read_json(state_path) if state_path.exists() else None
    group = read_json(args.baseline / "group.json")
    base = Path(group["checkpoint_path"])
    horizon = group["execution_horizon"]
    baseline_rows = journal(args.baseline)
    nominal = yaml.safe_load((ROOT / config["nominal_suite"]).read_text(encoding="utf-8"))
    scenes = compose_scenes(nominal, nominal["episodes_per_hole"], ROOT / settings["dataset"])
    by_id = {row["scene_id"]: row for row in baseline_rows}
    if not base.is_dir() or len(scenes) != 15 or len(baseline_rows) != 15 or set(by_id) != {
            scene["scene_id"] for scene in scenes}:
        raise ValueError("Expected a local VLA checkpoint and a complete 15-episode baseline")
    for scene in scenes:
        row = by_id[scene["scene_id"]]
        variation = {"target_hole": scene["target_hole"],
                     "peg_start": {"x_mm": scene["x_mm"], "y_mm": scene["y_mm"]}}
        sampled, _ = sample_variation(variation, scene["seed"], output)
        if (any(row.get(key) != value for key, value in scene.items())
                or row["execution_horizon"] != horizon or Path(row["checkpoint_path"]) != base
                or row["scene_configuration"] != sampled):
            raise ValueError(f"Baseline episode differs from the nominal protocol: {scene['scene_id']}")
    baseline_summary = matched_metrics(baseline_rows)
    if baseline_summary is None:
        raise ValueError("Baseline contains evaluation errors")
    contract = {"base": str(base), "horizon": horizon, "baseline": str(args.baseline),
                "scenes": scenes, "residual": config["residual"], "hour_seconds": config["hour_seconds"]}
    if prior and prior["contract"] != contract:
        raise ValueError("Saved Part 4 run uses a different checkpoint, cohort or configuration")
    state = prior or {"contract": contract, "evaluations": []}
    baseline = {"label": "Frozen VLA", "checkpoint": str(base), "metrics": baseline_summary,
                "episodes_directory": str(args.baseline / "episodes"), "training_seconds": 0}
    deadline = datetime.fromisoformat(config["deadline"])
    training = output / "residual"
    latest = training / "residual.pt"
    gated = args.experiment is not None
    simple_reward = config["residual"].get("reward_mode") == "simple_insertion"
    references = [baseline]
    reused_validation = None
    if gated:
        ungated = ROOT / "output/part4"
        archive = read_json(ungated / "ungated_residual.json")
        for index in (1, 2):
            label = f"hour-{index:02d}"
            directory = ungated / "evaluations" / label
            snapshot = next(item for item in archive["state"]["evaluations"] if item["label"] == label)
            rows = journal(directory)
            if {r["scene_id"] for r in rows} != set(by_id):
                raise ValueError(f"Incomplete ungated reference {label}")
            references.append({**snapshot, "label": f"Ungated RL ({index}h)",
                               "metrics": matched_metrics(rows), "training_seconds": index * 3600})
    if simple_reward:
        previous = read_json(ROOT / "output/insertion_gated_residual/paused.json")["state"]
        expected = ("base", "horizon", "scenes", "baseline")
        if (any(contract[key] != previous["contract"][key] for key in expected)
                or contract["residual"]["gate"] != previous["contract"]["residual"]["gate"]):
            raise ValueError("Saved gated validation used a different frozen policy, gate or evaluation cohort")
        for row in previous["evaluations"]:
            label = row["label"]
            if label == "validation":
                reused_validation = row["metrics"]
            references.append({**row, "label": f"Original gated {label}"})
        if reused_validation is None:
            raise ValueError("The original gated validation is missing")

    def wall():
        return (deadline - datetime.now(timezone.utc)).total_seconds()

    def save(stage, **details):
        state.update(stage=stage, supervisor_pid=os.getpid(),
                     remaining_budget_seconds=residual_remaining(ledger.data), **details)
        atomic_json(state_path, state)
        print(f"{datetime.now(timezone.utc).isoformat()} {stage} {details}", flush=True)

    def lease(mode, directory, seconds, reserve, **request):
        code, elapsed = supervise(mode, args.train_config, directory, None, seconds, reserve, ledger,
                                  worker_module="src.insertion_learning.pipeline_worker", extra_request={"horizon": horizon, **request})
        if code:
            raise RuntimeError(f"{mode} exited {code}. See {directory / (mode + '.log')}")
        return elapsed

    def publish():
        rows = [*references, *state["evaluations"]]
        atomic_json(output / "comparison.json", {"cohort": scenes, "results": rows,
                    "best_residual": state.get("best_residual"), "latest_residual": str(latest),
                    "remaining_budget_seconds": residual_remaining(ledger.data)})
        if gated:
            labels = [(f"Simplified reward {row['label']}" if simple_reward and row in state["evaluations"]
                       else row["label"]) for row in rows]
            lines = ["# Part 4 matched evaluation\n\n",
                     "| Metric | " + " | ".join(labels) + " |\n",
                     "| --- | " + " | ".join("---:" for _ in rows) + " |\n"]
            for title, key, spec in (
                ("Grasp success", "grasp", ".1%"), ("Geometric alignment", "alignment", ".1%"),
                ("Correct-hole entry ≥2 mm", "entry_2mm", ".1%"),
                ("Full compliant insertion", "success", ".1%"),
                ("Median correct-hole depth (mm)", "depth_mm", ".2f"),
                ("Peak contact force (N)", "max_force_N", ".2f"),
                ("Force-limit violations", "force_violations", ".1%"),
            ):
                lines.append(f"| {title} | " + " | ".join(format(row["metrics"][key], spec) for row in rows) + " |\n")
            lines.append("| Residual training compute (GPU-hours) | " + " | ".join(
                f"{row['training_seconds'] / 3600:.3f}" for row in rows) + " |\n")
            lines.append("| Failure reasons | " + " | ".join(
                ", ".join(f"{reason} {count}" for reason, count in sorted(row["metrics"]["failure_modes"].items()))
                or "None" for row in rows) + " |\n")
            atomic_text(output / "comparison.md", "".join(lines))
            return
        lines = ["# Part 4 matched evaluation\n\n",
                 "| Policy | Episodes | Grasp | Alignment | Insertion | Success | Median depth (mm) | P90 force (N) | Peak force (N) | Force violations |\n",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"]
        for row in rows:
            m = row["metrics"]
            cols = [str(m["episodes"]), *(f"{m[k]:.1%}" for k in ("grasp", "alignment", "insertion", "success")),
                    *(f"{m[k]:.2f}" for k in ("depth_mm", "p90_force_N", "max_force_N")),
                    f"{m['force_violations']:.1%}"]
            lines.append(f"| {row['label']} | " + " | ".join(cols) + " |\n")
        atomic_text(output / "comparison.md", "".join(lines))

    def evaluate(label):
        validation = label == "validation"
        if validation:
            checkpoint = output / "smoke/untrained.pt"
        else:
            candidates = training / "candidates"
            candidates.mkdir(exist_ok=True)
            checkpoint = candidates / f"{label}.pt"
        if not checkpoint.exists():
            pending = checkpoint.with_suffix(".tmp")
            shutil.copy2(latest, pending)
            pending.replace(checkpoint)
        directory = output / "evaluations" / label
        save("VALIDATING" if validation else "EVALUATING", evaluating=label)
        rows = journal(directory)
        if len(rows) != len(scenes) and wall() > 15:
            lease("pipeline_eval", directory, wall(), 5, work="checkpoint", checkpoint_path=str(base),
                  residual=str(checkpoint), info=group, scenes=scenes, evaluation=str(output / "evaluations"),
                  training=str(ledger.path.parent), rerun=False, media=False, per_episode_report=False,
                  validate_gate=validation, gate_videos=validation)
            rows = journal(directory)
        summary = matched_metrics(rows)
        if summary is None or {r["scene_id"] for r in rows} != set(by_id):
            raise RuntimeError(f"Incomplete matched evaluation in {directory}")
        previous = [*references, *state["evaluations"]]
        training_seconds = 0 if validation else ledger.data["residual_seconds"] - state["training_clock_origin"]
        state["evaluations"].append({
            "label": label, "checkpoint": str(checkpoint), "metrics": summary,
            "training_seconds": training_seconds,
            "episodes_directory": str(directory / "episodes"),
            "comparisons": {row["label"]: compare(row["metrics"], summary, config["thresholds"])
                            for row in previous},
        })
        if not validation:
            best = max((row for row in state["evaluations"] if row["label"] != "validation"),
                       key=lambda row: rank(row["metrics"]))
            state["best_residual"] = best["checkpoint"]
            atomic_json(output / "best_residual.json", best)
        save("EVALUATED", evaluating=None)
        publish()
        return summary

    if state.get("stage") in ("COMPLETE", "PAUSED"):
        return
    publish()
    if "training_clock_origin" not in state:
        smoke = output / "smoke"
        passed = smoke / "smoke_passed.json"
        if not passed.exists():
            save("SMOKE")
            seconds = min(config["smoke_seconds"], residual_remaining(ledger.data), wall())
            lease("residual_smoke", smoke, seconds, 8, work="residual", smoke=True, base=str(base),
                  residual_config=config["residual"])
        result = read_json(passed)
        if (result["base"], result["horizon"], result["config"], result["steps"]) != (
                str(base), horizon, config["residual"], 25):
            raise ValueError("Smoke report belongs to a different Part 4 run")
        if gated:
            validation = reused_validation or next(
                (row["metrics"] for row in state["evaluations"] if row["label"] == "validation"), None)
            if validation is None:
                validation = evaluate("validation")
            if (validation["grasp"] < baseline_summary["grasp"] or validation["premature_gate_episodes"]
                    or validation["gate_activated_episodes"] != len(scenes)):
                save("PAUSED", reason="Gate validation did not preserve grasp or activate cleanly on all 15 episodes")
                return
        origin = ledger.data.get("residual_seconds", 0)
        save("SMOKE_PASSED", training_clock_origin=origin, gate_validation_reused=simple_reward)

    origin = state["training_clock_origin"]
    hour = config["hour_seconds"]
    while True:
        active = ledger.data.get("residual_seconds", 0) - origin
        hourly_count = sum(row["label"].startswith("hour-") for row in state["evaluations"])
        due = (hourly_count + 1) * hour - active
        if gated and hourly_count:
            hours = [row["metrics"] for row in state["evaluations"] if row["label"].startswith("hour-")]
            last = hours[-1]
            if last["grasp"] < .8 or last["premature_gate_episodes"]:
                save("PAUSED", reason="Hourly grasp below 80% or a premature activation was observed")
                return
            history = [baseline_summary, *hours]
            if len(history) >= 3 and all(
                new["success"] <= old["success"] and new["entry_2mm"] <= old["entry_2mm"]
                and new["depth_mm"] < old["depth_mm"] + config["thresholds"]["depth_gain_mm"]
                for old, new in zip(history[-3:-1], history[-2:])
            ):
                save("PAUSED", reason="No meaningful insertion improvement in two hourly evaluations")
                return
        if state.get("evaluating"):
            evaluate(state["evaluating"])
            continue
        if due <= 1 and latest.is_file():
            evaluate(f"hour-{hourly_count + 1:02d}")
            continue
        allowance = min(residual_remaining(ledger.data), wall())
        if allowance <= 15:
            if latest.is_file() and active > hourly_count * hour + 15 and wall() > 15 and not any(
                    row["label"] == "final" for row in state["evaluations"]):
                evaluate("final")
            publish()
            save("COMPLETE", active_training_seconds=active, latest_residual=str(latest))
            return
        if due < 15 and latest.is_file():
            evaluate(f"hour-{hourly_count + 1:02d}")
            continue
        save("TRAINING", active_training_seconds=active, resumed=latest.is_file())
        lease("residual", training, min(due + 8, allowance), 8, work="residual", base=str(base),
              training_clock_origin=origin, residual_config=config["residual"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "output/part4")
    parser.add_argument("--config", type=Path, default=PIPELINE_CONFIG)
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.baseline = args.baseline.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = (args.output / "orchestrator.log").open("a", encoding="utf-8", buffering=1)
    config = normalize_pipeline_config(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if args.experiment:
        experiment = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
        name = experiment["name"]
        if name not in ("insertion_gated_residual", "insertion_gated_simple_reward") or args.output == ROOT / "output/part4":
            raise ValueError("The gated experiment requires its own output directory")
        if name == "insertion_gated_simple_reward":
            if args.output == ROOT / "output/insertion_gated_residual":
                raise ValueError("The simplified reward requires a fresh output directory")
            original = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_residual.yaml").read_text(encoding="utf-8"))
            config["residual"].update(gate=original["gate"], reward_mode="simple_insertion",
                                      gamma=experiment["gamma"], reward=experiment["reward"])
        else:
            config["residual"]["gate"] = experiment["gate"]
    args.train_config = ROOT / config["train_config"]
    settings = settings_from(args.train_config)
    part3 = ROOT / settings["output"]
    with FileLock(part3 / ".gpu-supervisor.lock", timeout=0):
        with FileLock(part3 / ".gpu-worker.lock", timeout=0):
            ledger = Ledger(part3 / "training", settings)
        run(args, config, settings, ledger)


if __name__ == "__main__":
    main()
