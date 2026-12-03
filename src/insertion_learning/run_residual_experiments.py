"""Persistent, wall-clock-limited screening and separate residual continuation."""
import argparse
import csv
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import median
from time import sleep

from filelock import FileLock, Timeout
import yaml

from src.paths import PART4_CONFIG_DIR, TRAIN_CONFIG
from src.vla_fine_tuning.checkpoint_report import atomic_text, json_lines
from src.insertion_learning.run_insertion_suite import matched_metrics
from src.stress_testing.stress_test import journal
from src.vla_fine_tuning.train import ROOT, Ledger, atomic_json, read_json, settings_from, supervise, timestamp


TASK = "ViperX-Part4-Extended-Continuation"
FIELDS = ("label", "status", "configuration", "training_seconds", "transitions", "transitions_per_second",
          "episodes", "grasp", "alignment", "entry_2mm", "success", "depth_mm", "final_depth_mm",
          "force_violations", "max_force_N", "drops", "failure_modes", "checkpoint", "reason")


def now():
    return datetime.now(timezone.utc)


def snapshot(source, target):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(".tmp")
        shutil.copy2(source, pending)
        pending.replace(target)
    return target


def summary(rows):
    result = matched_metrics(rows)
    if result:
        result["final_depth_mm"] = median(row["final_insertion_depth_mm"] for row in rows)
        result["drops"] = sum(row.get("peg_drop", False) for row in rows)
        for hole, group in result["by_hole"].items():
            subset = [row for row in rows if row["target_hole"] == hole]
            group.update(final_depth_mm=median(row["final_insertion_depth_mm"] for row in subset),
                         entry_2mm=sum(row["max_insertion_depth_mm"] >= 2 for row in subset) / len(subset))
    return result


def rank(row):
    m = row["metrics"]
    return (m["grasp"], m["success"], m["final_depth_mm"], m["depth_mm"],
            -m["force_violations"], -m["max_force_N"], m["entry_2mm"])


def eligible(row):
    m = row.get("metrics")
    return m and m["grasp"] >= .8 and not m.get("premature_gate_episodes")


def save_csv(path, columns, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


class Study:
    def __init__(self, args, ledger):
        self.args, self.ledger = args, ledger
        self.out = args.output
        self.path = self.out / "experiment_progress.json"
        self.spec = yaml.safe_load(args.presets.read_text(encoding="utf-8"))
        original = ROOT / "output/insertion_gated_residual"
        previous = read_json(original / "paused.json")["state"]["contract"]
        self.scenes = previous["scenes"]
        self.six = [scene for scene in self.scenes if scene["seed"] in (73021001, 73021005)]
        if Counter(row["target_hole"] for row in self.six) != {"left": 2, "middle": 2, "right": 2}:
            raise ValueError("Screen cohort must have exactly two episodes per hole")
        self.base = previous["base"]
        self.horizon = previous["horizon"]
        self.info = read_json(Path(previous["baseline"]) / "group.json")
        config = deepcopy(previous["residual"])
        simple = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_simple_reward.yaml").read_text(encoding="utf-8"))
        config.update(gamma=simple["gamma"], reward=simple["reward"], reward_mode="simple_insertion",
                      compensate_drop=True)
        self.presets = {}
        for key, values in self.spec["presets"].items():
            action = deepcopy(config)
            changes = {k: v for k, v in values.items() if k != "description"}
            if "insertion_bonus" in changes:
                action["reward"]["insertion_bonus"] = changes.pop("insertion_bonus")
                action["reward"]["terminal"]["success"] = changes.pop("completion_bonus")
            action.update(changes)
            self.presets[key] = action
        if self.path.exists():
            self.state = read_json(self.path)
            if self.presets != self.state["presets"]:
                raise ValueError("Presets changed after activation")
        else:
            self.state = {"activated_at": args.activated_at, "deadline": (
                datetime.fromisoformat(args.activated_at) + timedelta(minutes=120)).isoformat(),
                "presets": self.presets, "screen_cohort": self.six, "final_cohort": self.scenes,
                "runs": {}, "results": [], "phase": "screening"}
        self.deadline = datetime.fromisoformat(self.state["deadline"])
        self.references = []
        for directory in (ROOT / "output/part4", original, ROOT / "output/insertion_gated_simple_reward"):
            rows = read_json(directory / "comparison.json")["results"]
            for row in rows:
                if directory.name == "part4" and row["label"] != "Frozen VLA":
                    label = "Ungated " + row["label"]
                elif directory.name == "insertion_gated_residual" and row["label"] == "validation":
                    label = "Original gated validation"
                elif directory.name == "insertion_gated_simple_reward" and row["label"] != "validation" and (
                        "residual" in Path(row["checkpoint"]).parts and row["label"].startswith(("hour-", "final"))):
                    label = "Assignment simplified " + row["label"]
                elif directory.name == "part4" and row["label"] == "Frozen VLA":
                    label = row["label"]
                elif directory.name == "insertion_gated_residual" and row["label"].startswith("hour-"):
                    label = "Original gated " + row["label"]
                else:
                    continue
                episodes = journal(Path(row["episodes_directory"]).parent)
                duration = row.get("training_seconds")
                if duration is None and row["label"].startswith("hour-"):
                    duration = int(row["label"].split("-")[-1]) * 3600
                self.references.append({**row, "label": label, "status": "archived",
                                        "training_seconds": duration, "metrics": summary(episodes)})

    def wall(self):
        return (self.deadline - now()).total_seconds()

    def budget_rows(self, directory, mode):
        return [row for row in json_lines(self.ledger.history) if row["stage"] == mode
                and row["worker_directory"] == str(directory)]

    def spent(self, directory):
        return sum(row["elapsed_gpu_seconds"] for row in self.budget_rows(directory, "residual"))

    def cost(self, episodes):
        samples = [x["seconds_per_episode"] for x in self.state["results"] if x.get("seconds_per_episode")]
        # Allow for process startup, slower contact episodes, and saved results.
        per_episode = max(self.spec["episode_seconds_prior"], median(samples) * 1.08 if samples else 0)
        return 35 + per_episode * episodes

    def publish(self):
        self.state.update(supervisor_pid=os.getpid(), updated_at=timestamp(),
                          extended_training_seconds=self.ledger.data.get("residual_seconds", 0),
                          extended_evaluation_seconds=self.ledger.data.get("pipeline_evaluation_seconds", 0))
        atomic_json(self.path, self.state)
        rows = [*self.references, *self.state["results"]]
        atomic_json(self.out / "experiment_comparison.json", {
            "results": rows, "runs": self.state["runs"], "presets": self.presets,
            "phase": self.state["phase"], "deadline": self.state["deadline"],
            "promotion": self.state.get("promotion"), "selection": self.state.get("selection"),
            "extended_training_seconds": self.state["extended_training_seconds"],
            "extended_evaluation_seconds": self.state["extended_evaluation_seconds"],
        })
        flattened = [{**(row.get("metrics") or {}), **row} for row in rows]
        save_csv(self.out / "experiment_comparison.csv", FIELDS, flattened)
        lines = ["# Part 4 extended-budget screening", "",
                 f"Stage **{self.state['phase']}**. Screening deadline {self.state['deadline']}.", ""]
        lines.extend(["| Experiment | Status | Configuration | Train min | Active transitions | Transitions/s | n | Grasp | Align | Entry | Success | Median max / final depth (mm) | Force violations | Peak N | Drops | Checkpoint |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])

        def display(row, key, spec=""):
            return format(row[key], spec) if row.get(key) is not None else "—"

        for row in flattened:
            seconds = row.get("training_seconds")
            values = [row["label"], row.get("status", "evaluated"), row.get("configuration", "Archived reference"),
                      f"{seconds / 60:.2f}" if seconds is not None else "—",
                      display(row, "transitions"), display(row, "transitions_per_second", ".1f"),
                      display(row, "episodes"), *(display(row, key, ".1%") for key in
                          ("grasp", "alignment", "entry_2mm", "success")),
                      " / ".join(display(row, key, ".2f") for key in ("depth_mm", "final_depth_mm")),
                      display(row, "force_violations", ".1%"), display(row, "max_force_N", ".2f"),
                      display(row, "drops"), row.get("checkpoint") or "—"]
            lines.append("| " + " | ".join(str(value) for value in values) + " |")
        lines.extend(["", "## Queue", ""])
        for key, run in self.state["runs"].items():
            lines.append(f"- {key} · {run['status']} · {run.get('reason', '')}")
        for key in ("promotion", "selection"):
            if key in self.state:
                lines.extend(["", f"**{key.title()}** · {self.state[key]['reason']}"])
        atomic_text(self.out / "experiment_comparison.md", "\n".join(lines) + "\n")
        breakdown = []
        sources = {key: self.out / key / "train" for key in self.presets}
        sources["continuation"] = self.out / "continuation/train"
        for key, directory in sources.items():
            for row in json_lines(directory / "training.jsonl"):
                if self.state.get("phase") == "screening" and self.wall() < 15:
                    break
                breakdown.append({"experiment": key, **row, **row.get("active_reward_components", {})})
        save_csv(self.out / "reward_breakdown.csv",
                 ("experiment", "episode", "distribution", "completed", "active_training_seconds",
                  "active_residual_transitions", "full_episode_reward", "total_active_reward",
                  "horizontal_progress_reward", "insertion_depth_reward", "contact_force_penalty",
                  "residual_magnitude_penalty", "insertion_bonus", "terminal_penalty", "delayed_terminal_penalty",
                  "actor_loss", "critic_loss", "max_joint_correction_rad", "residual_saturation_fraction",
                  "grasp_success", "alignment_success", "insertion_success", "success", "peak_contact_force_N",
                  "max_insertion_depth_mm", "final_insertion_depth_mm", "failure_mode"), breakdown)
        print(f"{timestamp()} {self.state['phase']} {self.state['runs']}", flush=True)

    def lease(self, mode, directory, seconds, *, continuation=False, **request):
        if not continuation:
            seconds = min(seconds, self.wall() - 5)
        if seconds <= 15:
            return 124, 0.
        stop = self.out / ("continuation/stop.request" if continuation else "stop.request")
        return supervise(mode, TRAIN_CONFIG, directory, None, seconds, 8, self.ledger,
                         worker_module="src.insertion_learning.pipeline_worker", stop_file=stop,
                         extra_request={"horizon": self.horizon, **request})

    def train(self, key, directory, target, *, continuation=False):
        used = self.spent(directory)
        if target - used <= 15:
            return True
        code, _ = self.lease("residual", directory, target - used, continuation=continuation,
                             work="residual", base=self.base, residual_config=self.presets[key])
        return code == 0 and (directory / "residual.pt").exists()

    def evaluate(self, key, name, directory, checkpoint, scenes, allowed, *, continuation=False):
        previous = next((row for row in self.state["results"] if row["label"] == name), None)
        if previous:
            return previous
        evaluation = directory / name
        rows = journal(evaluation)
        if len(rows) != len(scenes):
            self.lease("pipeline_eval", evaluation, allowed, continuation=continuation, work="checkpoint",
                       checkpoint_path=self.base, residual=str(checkpoint), info=self.info, scenes=scenes,
                       evaluation=str(directory), training=str(directory), rerun=False, media=False,
                       per_episode_report=False)
            rows = journal(evaluation)
        complete = {row["scene_id"] for row in rows} == {row["scene_id"] for row in scenes}
        m = summary(rows) if complete else None
        if m and not eligible({"metrics": m}):
            status = "rejected"
        else:
            status = "evaluated" if m else "incomplete"
        train_directory = checkpoint.parent.parent
        log = json_lines(train_directory / "training.jsonl")
        elapsed = sum(row["elapsed_gpu_seconds"] for row in self.budget_rows(evaluation, "pipeline_eval"))
        used = self.spent(train_directory)
        transitions = log[-1]["active_residual_transitions"] if log else 0
        if continuation:
            transitions -= self.state["continuation"]["initial_transitions"]
        row = {"key": key, "label": name, "status": status, "configuration": self.spec["presets"][key]["description"],
               "training_seconds": used, "transitions": transitions, "checkpoint": str(checkpoint), "metrics": m,
               "transitions_per_second": transitions / used if used else None, "completed_episodes": len(rows),
               "seconds_per_episode": elapsed / len(rows) if m and elapsed else None,
               "episodes_directory": str(evaluation / "episodes"),
               "reason": "Grasp below 80% or a premature gate activation" if status == "rejected" else ""}
        self.state["results"].append(row)
        return row

    def stopped(self):
        return (self.out / "stop.request").exists()

    def screen(self):
        if self.state.get("selection"):
            return
        for key in self.presets:
            self.state["runs"].setdefault(key, {"status": "queued"})
        self.publish()
        safety = self.spec["final_report_reserve_seconds"]
        for index, key in enumerate(self.presets):
            run = self.state["runs"].setdefault(key, {"status": "queued"})
            if (any(row["label"] == f"{key} screen" for row in self.state["results"])
                    or run["status"] in ("rejected", "failed", "incomplete", "skipped")):
                continue
            if self.stopped():
                break
            left = len(self.presets) - index
            available = (self.wall() - safety - 2 * self.cost(15) - left * self.cost(6)) / left
            target = run.get("target_seconds", min(self.spec["screen_seconds"], int(available)))
            if target < 75:
                run.update(status="skipped", reason="Reserved time for matched finalist evaluations")
                self.publish()
                continue
            directory = self.out / key
            training = directory / "train"
            run.update(status="training", target_seconds=target)
            self.publish()
            if not self.train(key, training, target):
                run.update(status="failed", reason="Training worker failed or could not save a checkpoint")
                self.publish()
                continue
            candidate = snapshot(training / "residual.pt", training / "candidates/screen.pt")
            allowed = min(self.cost(6) + 120, self.wall() - safety - 2 * self.cost(15))
            row = self.evaluate(key, f"{key} screen", directory / "evaluations", candidate, self.six, allowed)
            run.update(status=row["status"], reason=row["reason"])
            self.publish()
        leaders = sorted([row for row in self.state["results"] if row["label"].endswith(" screen") and eligible(row)],
                         key=rank, reverse=True)[:2]
        self.state["phase"] = "promotion"
        self.state["promotion"] = {"keys": [row["key"] for row in leaders],
                                   "reason": "Top eligible candidates on the same six seeds by grasp, compliant "
                                   "success, final and max depth, force, then correct-hole entry."}
        self.publish()
        for index, leader in enumerate(leaders):
            key = leader["key"]
            name = f"{key} finalist"
            if self.stopped() or any(row["label"] == name for row in self.state["results"]):
                continue
            directory = self.out / key
            training = directory / "train"
            left = len(leaders) - index
            available = min(self.spec["promotion_seconds"],
                            (self.wall() - safety - left * self.cost(15)) / left)
            run = self.state["runs"][key]
            if available > 30 or "promotion_target" in run:
                run.setdefault("promotion_target", self.spent(training) + available)
                run["status"] = "promoted"
                self.publish()
                if not self.train(key, training, run["promotion_target"]):
                    run.update(status="failed", reason="Promotion training worker failed")
                    self.publish()
                    continue
            candidate = snapshot(training / "residual.pt", training / "candidates/finalist.pt")
            duration = (self.wall() - safety) / left
            row = self.evaluate(key, name, directory / "evaluations", candidate, self.scenes, duration)
            run.update(status=row["status"], reason=row["reason"])
            self.publish()
        finalists = [row for row in self.state["results"] if row["label"].endswith(" finalist") and eligible(row)]
        failures = {key for key, run in self.state["runs"].items() if run["status"] in ("failed", "rejected")}
        pool = finalists or [row for row in leaders if row["key"] not in failures]
        if self.stopped() or not pool:
            self.state["phase"] = "stopped" if self.stopped() else "inconclusive"
            self.state["selection"] = {"reason": "Study stopped or no eligible evaluated candidate."}
        else:
            best = max(pool, key=rank)
            self.state["phase"] = "selected"
            self.state["selection"] = {
                "key": best["key"], "checkpoint": best["checkpoint"], "source": best["label"],
                "transitions": best["transitions"],
            }
            self.review_selection()
        self.publish()

    def review_selection(self):
        selection = self.state["selection"]
        selected = next(row for row in self.state["results"] if row["label"] == selection["source"])
        other = [row for row in self.state["results"] if row["label"].endswith(" finalist") and row is not selected]
        p = None
        if selected["label"].endswith(" finalist") and len(other) == 1 and eligible(other[0]):
            def successes(row):
                return {r["scene_id"]: r["success"] for r in journal(Path(row["episodes_directory"]).parent)}

            a, b = successes(selected), successes(other[0])
            if len(a) == 15 and a.keys() == b.keys():
                up = sum(a[k] and not b[k] for k in a)
                down = sum(b[k] and not a[k] for k in a)
                n = up + down
                p = min(1., 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n)
        selection["paired_insertion_p_value"] = p
        selection["inconclusive"] = p is None or p >= .05
        verdict = ("Inconclusive insertion comparison. Continuation is provisional."
                   if selection["inconclusive"] else "Paired insertion outcomes distinguish the finalists.")
        selection["reason"] = f"{selected['key']} selected from {selected['label']}. {verdict}"

    def continuation(self):
        selection = self.state["selection"]
        if "key" not in selection:
            return
        key = selection["key"]
        self.review_selection()
        output = self.out / "continuation"
        training = output / "train"
        snapshot(Path(selection["checkpoint"]), training / "residual.pt")
        self.state.setdefault("continuation", {"initial_transitions": selection["transitions"],
                                              "started_at": timestamp()})
        self.state["phase"] = "continuation"
        if not (output / "best.json").exists():
            initial = next(row for row in self.state["results"] if row["label"] == selection["source"])
            atomic_json(output / "best.json", initial)
        self.publish()
        for hour in range(1, self.spec["continuation_hours"] + 1):
            if (output / "stop.request").exists():
                break
            if not self.train(key, training, hour * 3600 + 4, continuation=True):
                self.state["continuation"]["reason"] = "Training worker failed"
                break
            if (output / "stop.request").exists():
                break
            name = f"Continuation hour-{hour:02d}"
            candidate = snapshot(training / "residual.pt", training / f"candidates/hour-{hour:02d}.pt")
            row = self.evaluate(key, name, output / "evaluations", candidate, self.scenes,
                                self.cost(15) + 420, continuation=True)
            if eligible(row):
                best = max([r for r in self.state["results"] if eligible(r) and (
                    r["label"].startswith("Continuation") or r["label"] == selection["source"])], key=rank)
                self.state["continuation"]["best"] = best["checkpoint"]
                atomic_json(output / "best.json", best)
            self.publish()
        self.state["phase"] = "continuation_finished"
        self.publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "continue"))
    parser.add_argument("--output", type=Path, default=ROOT / "output/part4_extended")
    parser.add_argument("--presets", type=Path, default=PART4_CONFIG_DIR / "part4_extended.yaml")
    parser.add_argument("--activated-at", default=timestamp())
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = (args.output / f"{args.phase}.log").open("a", encoding="utf-8", buffering=1)
    ledger_dir = args.output / "compute"
    ledger_dir.mkdir(exist_ok=True)
    settings = settings_from(TRAIN_CONFIG)
    part3 = ROOT / settings["output"]
    for attempt in range(6):
        try:
            with FileLock(args.output / ".study.lock", timeout=0), FileLock(
                    part3 / ".gpu-supervisor.lock", timeout=0):
                with FileLock(part3 / ".gpu-worker.lock", timeout=0):
                    ledger = Ledger(ledger_dir, settings)
                study = Study(args, ledger)
                if args.phase == "screen":
                    if not (args.output / "oracle_comparison.md").exists() and study.wall() > 120:
                        from src.insertion_learning.residual_feasibility import write_audit

                        write_audit(args.output, study.presets["E1"]["gate"])
                    study.screen()
                else:
                    study.continuation()
            break
        except Timeout:
            if attempt == 5:
                raise
            sleep(3)
    if args.phase == "screen" and study.state.get("selection", {}).get("key"):
        subprocess.run(["schtasks.exe", "/Run", "/TN", TASK], check=True)


if __name__ == "__main__":
    main()
