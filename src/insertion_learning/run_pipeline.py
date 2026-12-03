"""Resume single-GPU VLA training, baseline stress tests, residual training, and final stress tests."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep
import traceback

from filelock import FileLock, Timeout
import numpy as np
import yaml

from src.paths import PIPELINE_CONFIG, TRAIN_CONFIG
from src.vla_fine_tuning.checkpoint_report import atomic_text, json_lines, regenerate
from src.vla_fine_tuning.evaluate_checkpoints import checkpoint_step, compose_scenes, group_info
from src.insertion_learning.pipeline_metrics import changing_holes, compare, metrics
from src.episode_generation.randomization import sample_variation
from src.stress_testing.stress_test import journal, plan, report
from src.vla_fine_tuning.train import Ledger, ROOT, atomic_json, read_json, settings_from, supervise, timestamp, train


def part3_active(budget):
    return budget["part3_seconds"] - budget["benchmark_seconds"] - budget.get("evaluation_seconds", 0)


def residual_remaining(budget):
    return max(0., budget["assignment_limit_seconds"] - budget["other_training_seconds"]
               - budget["part3_seconds"] + budget.get("evaluation_seconds", 0)
               - budget.get("residual_seconds", 0))


def normalize_pipeline_config(config):
    # Existing run manifests recorded the former repo-relative config path.
    if config["train_config"] == "train_config.yaml":
        return {**config, "train_config": TRAIN_CONFIG.relative_to(ROOT).as_posix()}
    return config


class Pipeline:
    def __init__(self, config):
        self.config = normalize_pipeline_config(yaml.safe_load(config.read_text(encoding="utf-8")))
        self.output = ROOT / self.config["output"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.pointer = self.output / "state.json"
        self.train_config = ROOT / self.config["train_config"]
        self.settings = settings_from(self.train_config)
        self.part3 = ROOT / self.settings["output"]
        self.training = self.part3 / "training"
        self.evaluation = ROOT / self.config["legacy_evaluation"]
        self.evaluation.mkdir(parents=True, exist_ok=True)
        self.nominal = yaml.safe_load((ROOT / self.config["nominal_suite"]).read_text(encoding="utf-8"))
        self.deadline = datetime.fromisoformat(self.config["deadline"])
        if self.deadline.tzinfo is None or min(self.config["hour_seconds"], self.config["max_attempts"]) <= 0:
            raise ValueError("Invalid pipeline limits or deadline")
        dataset = ROOT / self.settings["dataset"]
        self.nominal_scenes = compose_scenes(self.nominal, self.nominal["episodes_per_hole"], dataset)
        self.confirm_scenes = compose_scenes({**self.nominal, "seed": self.config["confirmation_seed"]},
                                             self.config["confirmation_per_hole"], dataset)
        self.stress_scenes = plan(ROOT / self.config["stress_suite"], self.config["stress_episodes"])
        training_seeds = {read_json(p)["scene_seed"]
                          for p in (dataset.parent / "attempts").glob("*.json")}
        stress_seeds = {scene["seed"] for scene in self.stress_scenes}
        if (len(stress_seeds) != len(self.stress_scenes) or stress_seeds & training_seeds or
                stress_seeds & {r["seed"] for r in self.nominal_scenes + self.confirm_scenes} or
                {r["seed"] for r in self.nominal_scenes} & {r["seed"] for r in self.confirm_scenes}):
            raise ValueError("Training, monitor, confirmation and stress seed cohorts must be disjoint")
        contract = {"config": self.config, "training_config": self.settings,
                    "hourly": self.nominal_scenes, "confirmation": self.confirm_scenes,
                    "stress": self.stress_scenes}
        manifest = self.output / "manifest.json"
        if manifest.exists():
            previous = read_json(manifest)
            previous["config"] = normalize_pipeline_config(previous["config"])
            if previous != contract:
                raise ValueError("Pipeline configuration or scene manifests changed. Use a different output directory.")
        atomic_json(manifest, contract)
        self.state = read_json(self.pointer) if self.pointer.exists() else {
            "stage": "BUILD_INFRASTRUCTURE", "history": [], "evaluations": [], "failures": {},
            "vla_streak": 0, "residual_streak": 0,
        }

    def wall(self, *, reserve=0):
        return max(0., (self.deadline - datetime.now(timezone.utc)).total_seconds() - reserve)

    def budget(self):
        return read_json(self.training / "gpu_budget.json")

    def save(self):
        atomic_json(self.pointer, self.state)

    def event(self, reason, **details):
        entry = {"timestamp": timestamp(), "stage": self.state["stage"], "reason": reason, **details}
        self.state["history"].append(entry)
        self.save()
        print(json.dumps(entry), flush=True)

    def transition(self, stage, reason, **details):
        previous = self.state["stage"]
        self.state["stage"] = stage
        self.event(reason, previous=previous, **details)

    def latest(self):
        path = self.training / read_json(self.training / "latest_checkpoint.json")["path"]
        if not checkpoint_step(path):
            raise RuntimeError(f"Missing or incomplete resumable VLA checkpoint: {path}")
        return path

    def live_clock(self, budget):
        active = budget.get("active", {})
        if active.get("stage") == "train":
            request = self.training / "worker_request.json"
            if request.exists():
                request = read_json(request)
                if request["mode"] == "train" and request["budget"].get("active") == active:
                    elapsed = min(active["seconds"], max(0., monotonic() - request["started"]))
                    return active["base"] + elapsed - budget["benchmark_seconds"] - budget.get("evaluation_seconds", 0)
        return part3_active(budget)

    def initialize(self):
        budget = self.budget()
        self.latest()
        active = self.live_clock(budget)
        self.state.update(activation=timestamp(), activated_active_seconds=active,
                          next_vla_seconds=active + self.config["hour_seconds"])
        self.reuse_legacy()
        self.transition("WAIT_FOR_VLA_TRAINING", "Activated hourly monitor without evaluating",
                        active_seconds=active, next_eval=self.state["next_vla_seconds"])

    def reuse_legacy(self):
        expected = {row["scene_id"]: row for row in self.nominal_scenes}
        legacy = self.evaluation / "scene_manifest.json"
        if not legacy.exists() or {r["scene_id"]: r for r in read_json(legacy)} != expected:
            return
        for directory in sorted((self.evaluation / "runs").glob("*")):
            info_path = directory / "group.json"
            if not info_path.exists():
                continue
            info = read_json(info_path)
            checkpoint = Path(info["checkpoint_path"])
            if info["execution_horizon"] != self.config["execution_horizon"] or not checkpoint_step(checkpoint):
                continue
            rows = journal(directory)
            if {r["scene_id"] for r in rows} != expected.keys():
                continue
            if any(any(row.get(k) != v for k, v in expected[row["scene_id"]].items()) or
                   row.get("scene_configuration") != self.nominal_specs([expected[row["scene_id"]]])[0]["sampled_values"]
                   for row in rows):
                continue
            summary = metrics(rows)
            if summary and ("best_vla" not in self.state or
                            compare(self.state["best_vla"]["metrics"], summary, self.config["thresholds"])["improved"]):
                self.state["best_vla"] = {"path": str(checkpoint), "metrics": summary, "group": str(directory)}
                self.event("Reused complete protocol-compatible checkpoint evaluation", checkpoint=str(checkpoint))

    def request_pause(self):
        budget = self.budget()
        if self.state["stage"] != "WAIT_FOR_VLA_TRAINING" or budget.get("active", {}).get("stage") != "train":
            return
        if (self.live_clock(budget) >= self.state["next_vla_seconds"] or self.wall() <= 60
                or self.manual_eval_request()):
            if not (self.training / "stop.request").exists():
                (self.training / "stop.request").touch()
                self.event("Requested checkpointed stop from existing training supervisor")

    def manual_eval_request(self):
        path = self.output / "evaluate.request"
        if not path.exists():
            return None
        request_id = path.read_text(encoding="utf-8").strip()
        return request_id if request_id != self.state.get("last_manual_eval_request") else None

    def vla_wait(self, ledger):
        active = part3_active(ledger.data)
        until_due = self.state["next_vla_seconds"] - active
        manual_request = self.manual_eval_request()
        if until_due <= 0 or manual_request:
            path = self.latest()
            self.state["candidate"] = str(path)
            if manual_request:
                self.state["last_manual_eval_request"] = manual_request
                self.state["next_vla_seconds"] = active
            reason = "On-demand nominal evaluation requested" if manual_request else "Additional active-training hour reached"
            self.transition("HOURLY_VLA_EVALUATION", reason,
                            active_seconds=active, checkpoint=str(path))
            return
        reserve = read_json(self.part3 / "benchmark/benchmark_results.json")["save_reserve_seconds"]
        if min(ledger.remaining(), self.wall()) <= reserve + 10:
            self.transition("SELECT_VLA_CHECKPOINT", "Part 3 allowance or assignment deadline reached")
            return
        train(self.train_config, self.settings, self.part3, ledger, True,
              stop_after=until_due, wall_seconds=self.wall())

    def used(self, directory):
        return sum(row["elapsed_gpu_seconds"] for row in json_lines(self.training / "gpu_budget_history.jsonl")
                   if row.get("worker_directory") == str(directory) and row["stage"] == "pipeline_eval")

    def worker(self, ledger, directory, stage, seconds, reserve, **request):
        if seconds <= reserve + 5:
            return 124
        code, _ = supervise(stage, self.train_config, directory, None, seconds, reserve, ledger,
                            worker_module="src.insertion_learning.pipeline_worker",
                            extra_request={"horizon": self.config["execution_horizon"], **request})
        if code not in (0, 124):
            raise RuntimeError(f"{stage} worker exited {code}. See {directory / (stage + '.log')}")
        return code

    def complete_group(self, rows, scenes):
        if {r["scene_id"] for r in rows} != {s["scene_id"] for s in scenes}:
            return None
        return metrics(rows)

    def hourly_vla(self, ledger):
        checkpoint = Path(self.state["candidate"])
        rows = json_lines(self.training / "metrics.jsonl")
        info = group_info(checkpoint, rows, self.config["execution_horizon"])
        directory = self.evaluation / "runs" / f"{checkpoint.name}-h{info['execution_horizon']}-hourly"
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "group.json", info)
        summary = self.complete_group(journal(directory), self.nominal_scenes)
        if summary is None:
            self.worker(ledger, directory, "pipeline_eval", self.wall(), 5,
                        work="checkpoint", checkpoint_path=str(checkpoint), info=info, scenes=self.nominal_scenes,
                        evaluation=str(self.evaluation), training=str(self.training), rerun=False,
                        media=False, per_episode_report=False)
            summary = self.complete_group(journal(directory), self.nominal_scenes)
        regenerate(self.evaluation, self.training)
        self.record_hour("vla", summary, directory, info)

    def nominal_specs(self, scenes):
        result = []
        for spec in scenes:
            variation = {"target_hole": spec["target_hole"],
                         "peg_start": {"x_mm": spec["x_mm"], "y_mm": spec["y_mm"]}}
            sampled, _ = sample_variation(variation, spec["seed"], self.output)
            result.append({**spec, "variation": "Nominal", "sampled_values": sampled})
        return result

    def nominal_eval(self, ledger, directory, path, scenes, cap, *, part):
        summary = self.complete_group(journal(directory), scenes)
        if summary is None:
            reserve = self.state.get("final_stress_reserve_seconds", 0) if part == "residual" else 0
            allowed = self.wall() if cap is None else min(cap - self.used(directory), self.wall(reserve=reserve))
            self.worker(ledger, directory, "pipeline_eval", allowed, 5, work="stress",
                        base=self.state["selected_vla_path"] if part == "residual" else path,
                        residual=path if part == "residual" else None,
                        scenes=self.nominal_specs(scenes), media=False)
        return self.complete_group(journal(directory), scenes)

    def record_hour(self, part, summary, directory, extra=None):
        candidate = self.state["candidate"]
        best_key, streak = f"best_{part}", f"{part}_streak"
        best = self.state.get(best_key)
        if part == "residual" and not best:
            best = self.state["best_vla"]
        entry = {"part": part, "checkpoint": candidate, "group": str(directory),
                 "metrics": summary, "comparison": None, "info": extra}
        self.state["evaluations"].append(entry)
        counter = f"next_{part}_seconds"
        self.state[counter] += self.config["hour_seconds"]
        destination = "WAIT_FOR_VLA_TRAINING" if part == "vla" else "TRAIN_RESIDUAL_RL"
        if summary is None:
            self.transition(destination, "Incomplete hourly evaluation. Plateau counter unchanged.",
                            checkpoint=candidate)
            return
        thresholds = self.config["thresholds"]
        comparison = compare(best["metrics"], summary, thresholds) if best else {"improved": True}
        if part == "residual":
            frozen = self.state["best_vla"]["metrics"]
            if summary["force_violations"] > frozen["force_violations"] or not compare(
                    frozen, summary, thresholds)["improved"]:
                comparison["improved"] = False
                comparison["regressions"] = [*comparison["regressions"], "frozen_vla_comparison"]
        entry["comparison"] = comparison
        if comparison["improved"]:
            self.state[best_key] = {"path": candidate, "metrics": summary, "group": str(directory)}
            self.state[streak] = 0
            self.transition(destination, "Selected newly improved compatible checkpoint", checkpoint=candidate)
            return
        self.state[streak] += 1
        holes = changing_holes(best["metrics"], summary, thresholds)
        reliability = self.reliable(summary)
        if self.state[streak] >= thresholds["consecutive"] and (part == "residual" or (reliability and not holes)):
            self.state["confirmation"] = {
                "part": part, "candidate": candidate, "best": best["path"],
                "baseline_is_vla": part == "residual" and best["path"] == self.state["selected_vla_path"],
                "directory": str(self.output / "confirmation" / f"{part}-{Path(candidate).stem}-{len(self.state['evaluations'])}"),
            }
            self.transition("CONFIRM_VLA_PLATEAU" if part == "vla" else "HOURLY_RESIDUAL_EVALUATION",
                            f"{part} candidate plateau. Starting matched confirmation.")
        else:
            self.transition(destination, "No substantial improvement against the best checkpoint",
                            streak=self.state[streak], improving_holes=holes, reliable_grasp_alignment=reliability)

    def reliable(self, summary):
        thresholds = self.config["thresholds"]
        return (summary["grasp"] >= thresholds["required_grasp"] and
                summary["alignment"] >= thresholds["required_alignment"])

    def confirm(self, ledger):
        conf = self.state["confirmation"]
        part = conf["part"]
        output = Path(conf["directory"])
        scenes = self.confirm_scenes
        cap = self.config["confirmation_cap_seconds"]
        available = cap - self.used(output / "candidate")
        best = self.nominal_eval(ledger, output / "reference", conf["best"], scenes, available,
                                 part="vla" if conf["baseline_is_vla"] else part)
        available = cap - self.used(output / "reference")
        candidate = self.nominal_eval(ledger, output / "candidate", conf["candidate"], scenes, available, part=part)
        thresholds = self.config["thresholds"]
        comparison = compare(best, candidate, thresholds) if best and candidate else None
        plateau = bool(comparison and not comparison["improved"] and (part == "residual" or (
            self.reliable(candidate) and not changing_holes(best, candidate, thresholds))))
        self.state["evaluations"].append({"confirmation": True, **conf, "reference_metrics": best,
                                          "metrics": candidate, "comparison": comparison, "plateau": plateau})
        self.state.pop("confirmation")
        self.state[f"{part}_streak"] = 0
        # Preserve the ranking on the 15-episode cohort. Confirmation uses new scenes.
        if plateau:
            self.transition("SELECT_VLA_CHECKPOINT" if part == "vla" else "SELECT_FINAL_CHECKPOINT",
                            f"{part} plateau confirmed on {len(scenes)} matched episodes per checkpoint")
        else:
            self.transition("WAIT_FOR_VLA_TRAINING" if part == "vla" else "TRAIN_RESIDUAL_RL",
                            "Confirmation incomplete or did not confirm a plateau")

    def select_vla(self):
        best = self.state.get("best_vla")
        if not best:
            self.state["blocker"] = "No complete compatible VLA evaluation is available for checkpoint selection"
            self.transition("GENERATE_REPORTS", self.state["blocker"])
            return
        self.state["selected_vla_path"] = best["path"]
        atomic_json(self.output / "selected_vla.json", {"checkpoint": best["path"],
                    "execution_horizon": self.config["execution_horizon"], "metrics": best["metrics"]})
        self.transition("RUN_BASELINE_STRESS_TEST", "Selected best compatible Part 3 checkpoint",
                        checkpoint=best["path"])

    def stress(self, ledger, name):
        output = self.output / name
        rows = journal(output)
        expected = sum(not bool(s.get("pending")) for s in self.stress_scenes)
        if len(rows) < expected:
            self.worker(ledger, output, "pipeline_eval", self.wall(), 5, work="stress",
                        base=self.state["selected_vla_path"],
                        residual=self.state.get("selected_residual") if name == "final" else None,
                        scenes=self.stress_scenes)
            rows = journal(output)
        report(output, self.stress_scenes, {name: rows})
        if name == "final":
            self.transition("GENERATE_REPORTS", "Final stress evaluation finished", completed=len(rows), runnable=expected)
            return
        good = [r for r in rows if r["failure_mode"] != "execution_error"]
        if len(rows) < expected or not good:
            self.state["blocker"] = f"Baseline stress test has {len(good)} valid results of {expected} runnable episodes"
            self.transition("GENERATE_REPORTS", self.state["blocker"])
            return
        self.state["final_stress_reserve_seconds"] = float(np.mean([r["episode_wall_seconds"] for r in good])
                                                            * expected * 1.15 + 180)
        self.transition("RESIDUAL_SMOKE_TEST", "Baseline stress test finished before residual training",
                        completed=len(rows), runnable=expected,
                        reserved_final_seconds=self.state["final_stress_reserve_seconds"])

    def residual_smoke(self, ledger):
        output = self.output / "residual_smoke"
        seconds = min(self.config["smoke_seconds"], residual_remaining(ledger.data),
                      self.wall(reserve=self.state["final_stress_reserve_seconds"]))
        code = self.worker(ledger, output, "residual_smoke", seconds, 8, work="residual", smoke=True,
                           base=self.state["selected_vla_path"], residual_config=self.config["residual"])
        if code or not (output / "memory.json").exists() or not read_json(output / "memory.json")["observed_within_limit"]:
            self.transition("SELECT_FINAL_CHECKPOINT", "Residual GPU smoke allowance expired or memory check failed")
            return
        self.state["next_residual_seconds"] = ledger.data.get("residual_seconds", 0) + self.config["hour_seconds"]
        self.transition("TRAIN_RESIDUAL_RL", "Residual smoke passed with measured memory within 8 GB allowance")

    def residual_train(self, ledger):
        output = self.output / "residual"
        residual_seconds = ledger.data.get("residual_seconds", 0)
        due = self.state["next_residual_seconds"] - residual_seconds
        if due <= 1:
            checkpoint = output / "residual.pt"
            if not checkpoint.exists():
                raise RuntimeError("Residual budget advanced without a resumable checkpoint")
            candidates = output / "candidates"
            candidates.mkdir(exist_ok=True)
            snapshot = candidates / f"hour-{self.state['next_residual_seconds']:.0f}.pt"
            tmp = snapshot.with_suffix(".tmp")
            shutil.copy2(checkpoint, tmp)
            tmp.replace(snapshot)
            self.state["candidate"] = str(snapshot)
            self.transition("HOURLY_RESIDUAL_EVALUATION", "Residual training hour reached")
            return
        allowed = min(residual_remaining(ledger.data), self.wall(reserve=self.state["final_stress_reserve_seconds"]))
        if allowed <= 15:
            self.transition("SELECT_FINAL_CHECKPOINT", "Residual training budget or time for the final stress test reached")
            return
        self.worker(ledger, output, "residual", min(due + 8, allowed), 8, work="residual",
                    base=self.state["selected_vla_path"], residual_config=self.config["residual"])
        if ledger.data.get("residual_seconds", 0) - residual_seconds < 5:
            raise RuntimeError("Residual worker made no progress")

    def hourly_residual(self, ledger):
        if "confirmation" in self.state:
            self.confirm(ledger)
            return
        candidate = self.state["candidate"]
        directory = self.output / "residual_evaluations" / Path(candidate).stem
        summary = self.nominal_eval(ledger, directory, candidate, self.nominal_scenes, None, part="residual")
        self.record_hour("residual", summary, directory)

    def select_final(self):
        best = self.state.get("best_residual")
        chosen = best["path"] if best else None
        self.state["selected_residual"] = chosen
        atomic_json(self.output / "selected_final.json", {
            "vla": Path(self.state["selected_vla_path"]).relative_to(ROOT).as_posix(),
            "residual": Path(chosen).relative_to(ROOT).as_posix() if chosen else None,
            "execution_horizon": self.config["execution_horizon"],
        })
        if best:
            self.transition("RUN_FINAL_STRESS_TEST", "Selected residual improved over the frozen VLA with force compliance")
        else:
            self.transition("GENERATE_REPORTS", "Standalone VLA retained. Reusing its matched stress results.")

    def reports(self):
        baseline = journal(self.output / "baseline")
        final = journal(self.output / "final")
        if (self.output / "selected_final.json").exists() and not self.state.get("selected_residual"):
            final = baseline
        report(self.output / "comparison", self.stress_scenes, {"Standalone VLA": baseline, "Selected final": final})
        budget = self.budget()
        training = part3_active(budget)
        benchmark = budget["benchmark_seconds"]
        residual = budget.get("residual_seconds", 0)
        other = budget["other_training_seconds"]
        evaluations = budget.get("evaluation_seconds", 0) + budget.get("pipeline_evaluation_seconds", 0)
        total = training + benchmark + residual + other
        atomic_json(self.output / "gpu_summary.json", {**budget, "part3_active_training_seconds": training,
                    "total_training_seconds": total, "total_evaluation_seconds": evaluations,
                    "total_combined_gpu_seconds": total + evaluations})
        for part in ("vla", "residual"):
            items = [e for e in self.state["evaluations"] if e["part"] == part]
            lines = [f"# {'Part 3 SmolVLA' if part == 'vla' else 'Part 4 residual SAC'}\n\n",
                     f"Selected checkpoint: {self.state.get('selected_vla_path') if part == 'vla' else self.state.get('selected_residual') or 'Standalone VLA'}\n\n",
                     f"GPU training hours: Part 3 {training/3600:.3f}, benchmark {benchmark/3600:.3f}, "
                     f"residual {residual/3600:.3f}, all training {total/3600:.3f}. "
                     f"Evaluation {evaluations/3600:.3f}, combined {(total+evaluations)/3600:.3f}.\n\n",
                     "| Evaluation | Checkpoint | Valid episodes | Grasp | Alignment | Insertion | Success | "
                     "P90 force (N) | Plateau confirmed |\n",
                     "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"]
            for item in items:
                m = item["metrics"]
                checkpoint = Path(item.get("checkpoint") or item["candidate"]).name
                cols = ([str(m["episodes"]), *(f"{m[key]:.0%}" for key in ("grasp", "alignment", "insertion", "success")),
                         f"{m['p90_force_N']:.2f}"] if m else ["—"] * 6)
                lines.append(f"| {'Confirmation' if item.get('confirmation') else 'Hourly'} | {checkpoint} | "
                             + " | ".join(cols) + f" | {item.get('plateau', '—')} |\n")
            atomic_text(self.output / f"{part}_report.md", "".join(lines))
        atomic_json(self.output / "checkpoint_evaluations.json", self.state["evaluations"])
        self.transition("COMPLETE", "Saved available reports and checkpoint selections",
                        blocker=self.state.get("blocker"))

    def run(self):
        if self.state["stage"] == "BUILD_INFRASTRUCTURE":
            self.initialize()
        handlers = {
            "WAIT_FOR_VLA_TRAINING": self.vla_wait, "HOURLY_VLA_EVALUATION": self.hourly_vla,
            "CONFIRM_VLA_PLATEAU": self.confirm, "SELECT_VLA_CHECKPOINT": lambda _: self.select_vla(),
            "RUN_BASELINE_STRESS_TEST": lambda ledger: self.stress(ledger, "baseline"),
            "RESIDUAL_SMOKE_TEST": self.residual_smoke, "TRAIN_RESIDUAL_RL": self.residual_train,
            "HOURLY_RESIDUAL_EVALUATION": self.hourly_residual, "SELECT_FINAL_CHECKPOINT": lambda _: self.select_final(),
            "RUN_FINAL_STRESS_TEST": lambda ledger: self.stress(ledger, "final"),
            "GENERATE_REPORTS": lambda _: self.reports(),
        }
        while self.state["stage"] != "COMPLETE":
            stage = self.state["stage"]
            try:
                with FileLock(self.part3 / ".gpu-supervisor.lock", timeout=0):
                    with FileLock(self.part3 / ".gpu-worker.lock", timeout=0):
                        ledger = Ledger(self.training, self.settings)
                    handlers[stage](ledger)
            except Timeout:
                self.request_pause()
                sleep(.5 if stage == "WAIT_FOR_VLA_TRAINING" else 5)
                continue
            except Exception as exc:
                self.state["failures"][stage] = self.state["failures"].get(stage, 0) + 1
                self.event("Stage attempt failed", error=str(exc), attempt=self.state["failures"][stage])
                traceback.print_exc()
                if self.state["failures"][stage] >= self.config["max_attempts"]:
                    self.state["blocker"] = f"{stage}: {exc}"
                    self.state["failures"].pop(stage)
                    self.defer_failed_stage(stage)
                else:
                    sleep(10)
            else:
                if self.state["failures"].pop(stage, None):
                    self.save()

    def defer_failed_stage(self, stage):
        reason = "Retry limit reached. Preserved checkpoints and completed episodes."
        if stage == "HOURLY_VLA_EVALUATION":
            self.record_hour("vla", None, self.evaluation)
        elif stage == "HOURLY_RESIDUAL_EVALUATION" and "confirmation" not in self.state:
            self.record_hour("residual", None, self.output / "residual_evaluations")
        elif stage in ("CONFIRM_VLA_PLATEAU", "HOURLY_RESIDUAL_EVALUATION"):
            part = self.state.pop("confirmation")["part"]
            self.state[f"{part}_streak"] = 0
            self.transition("WAIT_FOR_VLA_TRAINING" if part == "vla" else "TRAIN_RESIDUAL_RL", reason)
        elif stage == "WAIT_FOR_VLA_TRAINING":
            self.transition("SELECT_VLA_CHECKPOINT", reason)
        elif stage in ("RESIDUAL_SMOKE_TEST", "TRAIN_RESIDUAL_RL"):
            self.transition("SELECT_FINAL_CHECKPOINT", reason)
        elif stage == "GENERATE_REPORTS":
            self.transition("COMPLETE", reason, blocker=self.state["blocker"])
        else:
            self.transition("GENERATE_REPORTS", reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PIPELINE_CONFIG)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = args.log.open("a", encoding="utf-8", buffering=1)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".pipeline.lock", timeout=0):
            Pipeline(args.config).run()
    except Timeout:
        print("Pipeline already running.", flush=True)


if __name__ == "__main__":
    main()
