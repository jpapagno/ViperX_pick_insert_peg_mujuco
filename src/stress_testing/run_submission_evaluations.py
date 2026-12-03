"""Run the matched Part 6, Part 3 and Part 5 evaluations under an exclusive GPU lease."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from time import monotonic

from filelock import FileLock, Timeout
import numpy as np

from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.demonstrator.demonstrator import TARGET_HOLES
from src.language_generalization.language_trials import WORDING, language_rows
from src.stress_testing.stress_test import evaluate, export_examples, journal, plan
from src.stress_testing.submission_reports import DIAGNOSTICS, plots, suite_report
from src.vla_fine_tuning.train import ROOT, atomic_json, read_json, timestamp


ORDER = ("part6", "instruction_conditioning", "part5")
DEFAULT_BASE = ROOT / "output/part3/training/final/00109477"
PART6 = ROOT / "docs/part6_variations.yaml"
RL_PROGRESS = ROOT / "output/part4_parallel_insertion/curriculum_progress.json"


def build_plans():
    part6 = plan(PART6, 20, matched_trials=True)
    for spec in [s for s in part6 if s["variation"] == "Nominal"]:
        original = deepcopy(spec)
        original.update(scene_id=spec["scene_id"].replace("00-", "original-"),
                        variation="Original actuators")
        original["sampled_values"]["actuator"] = "original"
        part6.append(original)
    for spec in [s for s in part6 if s["variation"] == "Nominal"]:
        part6.append({**deepcopy(spec), "scene_id": "calibrated-" + spec["scene_id"],
                      "variation": "Calibrated actuators"})
    return {"part6": part6, "instruction_conditioning": language_rows({"nominal": WORDING["nominal"]}, 10),
            "part5": language_rows(WORDING, 5)}


def trial_key(row):
    return json.dumps({key: row[key] for key in ("inference_seed", "instruction", "target_hole", "sampled_values")},
                      sort_keys=True, separators=(",", ":"))


def archive_execution_errors(output):
    """Make failed attempts eligible for retry while keeping their original journals."""
    attempt = timestamp().replace(":", "-")
    counts = {}
    for suite in ORDER:
        folder = output / suite
        errors = [row for row in journal(folder) if row["failure_mode"] == "execution_error"]
        if not errors:
            continue
        archive = folder / "execution_error_attempts" / attempt
        archive.mkdir(parents=True, exist_ok=True)
        for row in errors:
            name = f"{row['scene_id']}.json"
            (folder / "episodes" / name).rename(archive / name)
        counts[suite] = len(errors)
    return counts


class Submission:
    def __init__(self, args, plans, contract):
        self.out, self.plans, self.contract = args.output, plans, contract
        self.started = monotonic()
        self.episode_rows = {suite: {r["scene_id"]: r for r in journal(self.out / suite)} for suite in ORDER}
        self.tables = {}
        self.stage = None
        self.pid = os.getpid()

    def remaining(self):
        return not (self.out / "stop.request").exists()

    def progress(self, status, **extra):
        totals = {}
        for name in ORDER:
            rows = list(self.episode_rows[name].values())
            errors = sum(r["failure_mode"] == "execution_error" for r in rows)
            totals[name] = {"planned": len(self.plans[name]), "recorded": len(rows), "execution_errors": errors,
                            "scored": len(rows) - errors, "remaining": len(self.plans[name]) - len(rows) + errors,
                            "reused": sum("reused_from" in r for r in rows),
                            "official_successes": sum(r["success"] for r in rows),
                            "correct_approaches": sum(bool(r.get("correct_hole_approach")) for r in rows)}
        try:
            rl = read_json(RL_PROGRESS) if RL_PROGRESS.exists() else None
        except OSError:
            rl = None
        atomic_json(self.out / "progress.json", {"status": status, "pid": self.pid, "updated": timestamp(),
                                                "stage": self.stage, "session_wall_seconds": monotonic() - self.started,
                                                "suites": totals, "parallel_insertion_rl": rl, **extra})

    def report(self, suite):
        folder = self.out / suite
        folder.mkdir(exist_ok=True)
        rows = list(self.episode_rows[suite].values())
        self.tables[suite] = suite_report(folder, suite, self.plans[suite], rows)
        self.combined()

    def combined(self):
        c = self.contract
        lines = ["# Submission evaluation results", "",
                 f"Frozen checkpoint `{c['checkpoint']}`, horizon **{c['horizon']}**, "
                 f"chunk size **{c['inference']['chunk_size']}**, denoising steps **{c['inference']['num_steps']}**.",
                 "GPU evaluation uses the existing episode protocol, including the hard force stop.",
                 "", "[Run manifest and all planned seeds](manifest.json) · [Live status](progress.json)",
                 "", "## Diagnostic definitions", "", DIAGNOSTICS, "", "## Part 6 ranges", "",
                 "```yaml", PART6.read_text(encoding="utf-8").strip(), "```", "",
                 "Calibrated actuators reuses the nominal simulator controller and matching seeds. "
                 "The separately validated real-arm Part 7 comparison is incomplete.", "",
                 "## Exact language prompts", ""]
        for name, prompt in WORDING.items():
            lines.extend(f"- {name} · {hole} · {prompt(hole)}" for hole in TARGET_HOLES)
        for suite in ORDER:
            n = sum(row["failure_mode"] != "execution_error" for row in self.episode_rows[suite].values())
            lines.extend(["", f"## {suite.replace('_', ' ').title()}", "",
                          f"Scored {n}/{len(self.plans[suite])} episodes. "
                          f"[Suite report]({suite}/summary.md) · [Episode JSON]({suite}/episodes.json)", "",
                          self.tables.get(suite, "Waiting for evaluation.")])
            links = sorted(path.name for path in (self.out / suite).glob("*.png"))
            if links:
                lines += ["", " · ".join(f"[{name}]({suite}/{name})" for name in links)]
        lines.extend(["", "## Reproduce", "", "```powershell",
                      "output/part3/venv/Scripts/python.exe -B -m src.stress_testing.run_submission_evaluations",
                      "```", "", "The same command resumes the existing manifest and skips journaled episodes. "
                      "Add `--retry-errors` to archive and rerun execution errors."])
        atomic_text(self.out / "combined_summary.md", "\n".join(lines) + "\n")

    def on_episode(self, row):
        self.episode_rows[self.stage][row["scene_id"]] = row
        self.report(self.stage)
        self.progress("evaluating", last_episode=row["scene_id"])

    def copy_calibrated(self, folder, source):
        for camera in ("front", "wrist"):
            initial = folder / "frames" / f"{source['scene_id'].split('-')[0]}-{camera}.png"
            alias = folder / "frames" / f"calibrated-{camera}.png"
            if initial.exists() and not alias.exists():
                copyfile(initial, alias)

    def reuse(self, spec, source, source_suite, folder):
        row = {**source, **spec, "reused_from": {"suite": source_suite, "scene_id": source["scene_id"]}}
        row.pop("trace", None)
        destination = folder / "episodes" / f"{spec['scene_id']}.json"
        destination.parent.mkdir(exist_ok=True)
        atomic_json(destination, row)
        if self.stage == "part6":
            self.copy_calibrated(folder, source)
        self.on_episode(row)

    def run(self, policy, memory_check):
        previous = {}
        for suite in ORDER:
            if not self.remaining():
                return
            self.stage = suite
            self.progress("evaluating")
            folder = self.out / suite
            folder.mkdir(exist_ok=True)
            existing = self.episode_rows[suite]
            plans = self.plans[suite]
            primary = [s for s in plans if s["variation"] != "Calibrated actuators"]
            for spec in primary:
                if spec["scene_id"] not in existing and trial_key(spec) in previous:
                    source_suite, row = previous[trial_key(spec)]
                    self.reuse(spec, row, source_suite, folder)
            evaluate(primary, folder, policy, remaining=self.remaining, media=suite == "part6",
                     memory_check=memory_check, after_episode=self.on_episode,
                     trajectories=suite == "instruction_conditioning", failures_per_variation=True)
            for spec in primary:
                row = existing.get(spec["scene_id"])
                if row and row["failure_mode"] != "execution_error":
                    previous.setdefault(trial_key(row), (suite, row))
            for spec in plans[len(primary):]:
                if spec["scene_id"] not in existing and trial_key(spec) in previous:
                    source_suite, row = previous[trial_key(spec)]
                    self.reuse(spec, row, source_suite, folder)
            if self.remaining() and suite == "part6":
                missing = [s for s in plans[len(primary):] if s["scene_id"] not in existing]
                evaluate(missing, folder, policy, remaining=self.remaining, memory_check=memory_check,
                         after_episode=self.on_episode, failures_per_variation=True)
            self.report(suite)
            plots(folder, suite, plans, list(existing.values()))
            if suite == "part6":
                export_examples(folder, self.remaining)
            self.combined()


class FixedAction:
    """CPU smoke policy that exercises the same episode, journal and reports."""
    needs_observation = False
    needs_state = True

    def reset(self):
        pass

    def act(self, observation):
        return np.clip(observation["observation.state"], [-3.14] * 6 + [0], [3.14] * 6 + [1])


def smoke(output, plans):
    path = output / "smoke"
    path.mkdir(exist_ok=True)
    rows = evaluate(plans["part6"][:1], path, FixedAction())
    if len(rows) != 1 or rows[0]["failure_mode"] == "execution_error":
        raise RuntimeError(f"Evaluation smoke failed: {rows}")
    row = rows[0]
    assert row["measurement_status"] == "no_held_sample_in_vertical_window"
    assert row["min_target_xy_mm"] is None and not row["correct_hole_approach"]
    suite_report(path, "part6", plans["part6"][:1], rows)
    plots(path, "part6", plans["part6"][:1], rows)
    atomic_json(path / "passed.json", {"passed": True, "updated": timestamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/submission_evaluations")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="Archive failed attempts and retry them")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    plans = build_plans()
    with FileLock(args.output / ".submission.lock", timeout=0):
        if not (args.output / "smoke/passed.json").exists():
            smoke(args.output, plans)
        if args.smoke_only:
            return
        from src.insertion_learning.pipeline_worker import memory_guard
        from src.vla_fine_tuning.policy import Policy, model_path

        base = args.checkpoint.resolve()
        config_path = model_path(base) / "config.json"
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        contract = {"checkpoint": str(base), "horizon": args.horizon,
                    "inference": {k: config[k] for k in ("chunk_size", "num_steps", "n_obs_steps")},
                    "config_sha256": sha256(config_bytes).hexdigest(), "scenes": plans,
                    "diagnostic_version": 1}
        manifest = args.output / "manifest.json"
        if manifest.exists() and read_json(manifest) != contract:
            raise ValueError("Saved evaluation contract differs. Resume with the original settings or use a new output.")
        atomic_json(manifest, contract)
        if args.retry_errors:
            from src.episode_generation.randomization import compile_scene

            examples = {spec["variation"]: spec for spec in plans["part6"]}
            for spec in examples.values():
                compile_scene(spec["sampled_values"])
            print(f"Archived execution errors for retry: {archive_execution_errors(args.output)}", flush=True)
        run = Submission(args, plans, contract)
        for name in ORDER:
            run.report(name)
        run.progress("queued_for_gpu")
        print("Queued behind the shared GPU supervisor and worker locks.", flush=True)
        supervisor = FileLock(ROOT / "output/part3/.gpu-supervisor.lock")
        worker = FileLock(ROOT / "output/part3/.gpu-worker.lock")
        try:
            while run.remaining():
                try:
                    with supervisor.acquire(timeout=10), worker.acquire(timeout=10):
                        run.progress("loading_frozen_vla")
                        with memory_guard(7168, 7680, args.output) as memory_check:
                            policy = Policy(base, execution_horizon=args.horizon, final=False)
                            policy.model.requires_grad_(False)
                            run.run(policy, memory_check)
                        missing = any(len(run.episode_rows[s]) != len(plans[s]) for s in ORDER)
                        errors = any(row["failure_mode"] == "execution_error"
                                     for rows in run.episode_rows.values() for row in rows.values())
                        run.progress("stopped" if missing else "complete_with_errors" if errors else "complete")
                        break
                except Timeout:
                    continue
            else:
                run.progress("stopped")
        except Exception as error:
            run.progress("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
