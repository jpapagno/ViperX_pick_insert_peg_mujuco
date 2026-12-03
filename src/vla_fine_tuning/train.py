"""Run Part 3 preflight, a bounded benchmark, or a supervised training run."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep

from filelock import FileLock
import yaml

from src.paths import ROOT, TRAIN_CONFIG


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    for _ in range(20):
        try:
            pending.replace(path)
            return
        except PermissionError:
            sleep(.05)
    pending.replace(path)


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, allow_nan=False) + "\n")
        file.flush()


def settings_from(path):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not 0 < settings["part3_limit_seconds"] <= 25200 or not 0 < settings["assignment_limit_seconds"] <= 43200:
        raise ValueError("Part 3 and assignment limits must be at most seven and twelve hours")
    if not 0 < settings["benchmark_limit_seconds"] <= 300:
        raise ValueError("Benchmark allowance must be at most five minutes")
    if not 0 < settings["allocator_limit_mib"] < settings["experiment_limit_mib"] < 8192:
        raise ValueError("The allocator and experiment must leave headroom within 8 GiB")
    if min(settings["prior_part3_gpu_seconds"], settings["prior_other_training_gpu_seconds"]) < 0:
        raise ValueError("Prior GPU usage must be nonnegative")
    if settings["precision"] not in ("bf16", "fp32"):
        raise ValueError("Supported precision settings are bf16 and fp32")
    return settings


class Ledger:
    def __init__(self, training, settings):
        self.path = training / "gpu_budget.json"
        self.history = training / "gpu_budget_history.jsonl"
        self.data = read_json(self.path) if self.path.exists() else {
            "part3_seconds": settings["prior_part3_gpu_seconds"],
            "other_training_seconds": settings["prior_other_training_gpu_seconds"],
            "benchmark_seconds": 0.0,
        }
        self.data.update(part3_limit_seconds=settings["part3_limit_seconds"],
                         assignment_limit_seconds=settings["assignment_limit_seconds"])
        self.data["other_training_seconds"] = max(self.data["other_training_seconds"],
                                                  settings["prior_other_training_gpu_seconds"])
        active = self.data.get("active")
        if active:
            # With no confirmed end time, charge the full outstanding GPU lease.
            self.commit(active["base"], active["seconds"], active["stage"], "stale_lease")
        atomic_json(self.path, self.data)

    def remaining(self):
        trained = self.data["part3_seconds"] - self.data.get("evaluation_seconds", 0)
        return max(0, min(self.data["part3_limit_seconds"] - trained,
                          self.data["assignment_limit_seconds"] - trained
                          - self.data["other_training_seconds"] - self.data.get("residual_seconds", 0)))

    @staticmethod
    def bucket(stage):
        return {"pipeline_eval": "pipeline_evaluation_seconds", "residual": "residual_seconds",
                "residual_smoke": "residual_seconds"}.get(stage, "part3_seconds")

    def lease(self, stage, seconds, child_dir):
        self.data["active"] = {"stage": stage, "seconds": seconds,
                               "base": self.data.get(self.bucket(stage), 0), "supervisor_pid": os.getpid(),
                               "worker_directory": str(child_dir), "started": timestamp()}
        atomic_json(self.path, self.data)
        return self.data["active"]["base"]

    def heartbeat(self, base, elapsed):
        self.data[self.bucket(self.data["active"]["stage"])] = base + elapsed
        atomic_json(self.path, self.data)

    def commit(self, base, elapsed, stage, outcome):
        active = self.data.pop("active", None)
        self.data[self.bucket(stage)] = base + elapsed
        if stage == "benchmark":
            self.data["benchmark_seconds"] += elapsed
        if stage == "evaluate":
            self.data["evaluation_seconds"] = self.data.get("evaluation_seconds", 0) + elapsed
        atomic_json(self.path, self.data)
        append_jsonl(self.history, {"timestamp": timestamp(), "stage": stage,
                                   "elapsed_gpu_seconds": elapsed, "outcome": outcome,
                                   "worker_directory": active["worker_directory"] if active else None,
                                   **self.data})


def timestamp(seconds=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def terminate_tree(child):
    if os.name == "nt":
        # The Windows venv executable is a redirector with a separate Python child.
        subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if child.poll() is None:
        child.kill()


def supervise(mode, config, child_dir, batch, seconds, reserve, ledger, resume=None,
              *, worker_module="src.vla_fine_tuning.train", extra_request=None, stop_after=None, stop_file=None):
    child_dir.mkdir(parents=True, exist_ok=True)
    (child_dir / "stop.request").unlink(missing_ok=True)
    started = monotonic()
    deadline = started + seconds
    base = ledger.lease(mode, seconds, child_dir)
    command = [sys.executable, "-u", "-m", worker_module, "_worker",
               "--config", str(config), "--request", str(child_dir / "worker_request.json")]
    request = {"mode": mode, "out": str(child_dir), "batch": batch, "started": started,
               "deadline": deadline, "reserve": reserve, "budget": dict(ledger.data),
               "resume": str(resume) if resume else None, **(extra_request or {})}
    atomic_json(child_dir / "worker_request.json", request)
    exit_code = None
    outcome = "failed"
    log_path = child_dir / {"benchmark": "benchmark.log", "train": "training.log"}.get(mode, f"{mode}.log")
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n{timestamp()} {shlex.join(command)}\n")
            log.flush()
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=os.name != "nt")
            try:
                atomic_json(child_dir / "launch.json", {
                    "launcher_pid": os.getpid(), "pid": child.pid, "command": command,
                    "launch_timestamp": timestamp(), "deadline": timestamp(max(0, deadline - monotonic())),
                    "gpu_seconds_allocated": seconds, "checkpoint_reserve_seconds": reserve,
                })
                next_update = started
                stop_at = started + stop_after if stop_after is not None else float("inf")
                while child.poll() is None:
                    now = monotonic()
                    if now >= stop_at or (stop_file is not None and stop_file.exists()):
                        (child_dir / "stop.request").touch()
                        stop_at = float("inf")
                    if now >= deadline - 1:
                        terminate_tree(child)
                        outcome = "hard_deadline"
                        break
                    if now >= next_update:
                        ledger.heartbeat(base, now - started)
                        next_update = now + 10
                    sleep(min(.25, deadline - now))
                exit_code = child.wait()
                if outcome != "hard_deadline":
                    outcome = "completed" if exit_code == 0 else "failed"
            finally:
                if child.poll() is None:
                    terminate_tree(child)
                    child.wait()
    finally:
        elapsed = monotonic() - started
        ledger.commit(base, elapsed, mode, outcome)
    if outcome != "completed" and (child_dir / "training_status.json").exists():
        status = read_json(child_dir / "training_status.json")
        atomic_json(child_dir / "training_status.json", {**status, "state": outcome,
                                                        "exit_code": exit_code})
    return exit_code, elapsed


def benchmark(config, settings, root, ledger):
    directory = root / "benchmark"
    if (directory / "benchmark_results.json").exists():
        raise RuntimeError("The validated benchmark already exists")
    if not (root / "preflight.json").is_file():
        raise RuntimeError("Run CPU preflight first")
    for batch in (4, 2, 1):
        if batch > settings["batch_size"] or settings["effective_batch_size"] % batch:
            continue
        allowance = min(ledger.remaining(), settings["benchmark_limit_seconds"]
                        - ledger.data["benchmark_seconds"])
        if allowance < 40:
            raise RuntimeError("Too little benchmark time remains for validation")
        trial = directory / f"batch-{batch}"
        if trial.exists():
            trial = directory / f"batch-{batch}-{os.getpid()}"
        code, elapsed = supervise("benchmark", config, trial, batch, allowance, 45, ledger)
        if code:
            log = (trial / "benchmark.log").read_text(encoding="utf-8", errors="replace")
            if any(marker in log for marker in ("OutOfMemoryError", "GPU memory guard exceeded",
                                                "Benchmark exceeded VRAM allowance")):
                print(f"Batch {batch} exceeded available VRAM", flush=True)
                continue
            raise RuntimeError(f"Benchmark failed; see {trial / 'benchmark.log'}")
        report = read_json(trial / "worker_result.json")
        reserve = max(45, report["checkpoint_seconds"] * 4 + 2 * report["seconds_per_step"])
        steps = estimate_steps(ledger.remaining(), reserve, report, settings)
        samples = steps * report["effective_batch_size"]
        report.update(allocation_seconds=elapsed, cumulative_gpu_seconds=ledger.data["part3_seconds"],
                      benchmark_gpu_seconds=ledger.data["benchmark_seconds"],
                      remaining_gpu_seconds=ledger.remaining(), save_reserve_seconds=reserve,
                      estimated_steps=steps, estimated_samples=samples,
                      estimated_dataset_passes=samples / report["timesteps"],
                      training_config=settings)
        atomic_json(directory / "benchmark_results.json", report)
        (directory / "benchmark_summary.md").write_text(
            "# SmolVLA GPU benchmark\n\n"
            f"{report['warmup_steps']} warmup and {report['measured_steps']} measured steps. "
            f"Batch {batch}, effective batch {report['effective_batch_size']}, {report['precision']} precision.\n\n"
            f"- {report['samples_per_second']:.2f} samples/s and {report['seconds_per_step']:.3f} s/step.\n"
            f"- {report['gpu']} with {report['gpu_total_mib']:.0f} MiB. CUDA peaks "
            f"{report['cuda_peak_allocated_mib']:.0f} MiB allocated and {report['cuda_peak_reserved_mib']:.0f} MiB reserved. "
            f"NVML peak {report['device_peak_mib']:.0f} MiB device-wide with "
            f"{report['device_baseline_mib']:.0f} MiB baseline.\n"
            f"- Mean device utilization {report['gpu_average_utilization_pct']:.1f}%, "
            f"data loading {report['data_seconds']:.3f} s/step, checkpoint {report['checkpoint_seconds']:.2f} s.\n"
            f"- {report['cumulative_gpu_seconds'] / 3600:.4f} GPU-hours consumed. "
            f"Estimated {steps:,} steps, {samples:,} samples and {report['estimated_dataset_passes']:.2f} "
            "dataset passes within the remaining allocation.\n",
            encoding="utf-8")
        print(f"Benchmark passed; {directory / 'benchmark_results.json'}", flush=True)
        return
    raise RuntimeError("No permitted batch size passed the benchmark")


def estimate_steps(remaining, reserve, benchmark, settings):
    checkpoints = max(0, int((remaining - reserve) / settings["checkpoint_seconds"]))
    usable = max(0, remaining - reserve - checkpoints * benchmark["checkpoint_seconds"])
    return int(usable / benchmark["seconds_per_step"])


def train(config, settings, root, ledger, resume, *, stop_after=None, wall_seconds=None):
    directory = root / "training"
    report = read_json(root / "benchmark/benchmark_results.json")
    if not all(report[key] for key in ("optimizer_update_verified", "freeze_verified",
                                      "checkpoint_reload_verified", "inference_environment_verified")):
        raise RuntimeError("Training requires successful benchmark validation")
    pointer = directory / "latest_checkpoint.json"
    if resume:
        checkpoint = directory / read_json(pointer)["path"]
    else:
        if pointer.exists() or (directory / "metrics.jsonl").exists():
            raise RuntimeError("An existing run needs the resume command")
        checkpoint = None
    if settings != report["training_config"]:
        raise RuntimeError("Training requires the same configuration as the benchmark")
    seconds = ledger.remaining()
    reserve = report["save_reserve_seconds"]
    if stop_after is not None:
        seconds = min(seconds, stop_after + reserve + 10)
    if wall_seconds is not None:
        seconds = min(seconds, wall_seconds)
    steps = estimate_steps(seconds, reserve, report, settings)
    if not steps:
        raise RuntimeError("Insufficient remaining GPU budget for training and checkpoint")
    selected = {**settings, "batch_size": report["batch_size"],
                "estimated_additional_steps": steps, "save_reserve_seconds": reserve}
    (directory / "train_config.yaml").write_text(yaml.safe_dump(selected), encoding="utf-8")
    code, _ = supervise("train", config, directory, report["batch_size"], seconds, reserve,
                        ledger, checkpoint, stop_after=stop_after)
    if code:
        raise RuntimeError(f"Training exited with code {code}; see {directory / 'training.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "benchmark", "train", "resume", "stop", "_worker"))
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--supervisor-log", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = args.config.resolve()
    settings = settings_from(config)
    root = (ROOT / settings["output"]).resolve()
    os.chdir(ROOT)
    training = root / "training"
    training.mkdir(parents=True, exist_ok=True)
    if args.supervisor_log:
        stream = args.supervisor_log.open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = stream
    if args.command == "stop":
        (training / "stop.request").touch()
        return
    if args.command == "preflight":
        from src.vla_fine_tuning.training_runtime import preflight

        preflight(settings, root)
        return
    worker_lock = FileLock(root / ".gpu-worker.lock")
    if args.command == "_worker":
        with worker_lock.acquire(timeout=0):
            request = read_json(args.request)
            done = Event()

            def watchdog():
                if not done.wait(max(0, request["deadline"] - monotonic() - 1)):
                    os._exit(124)

            Thread(target=watchdog, daemon=True).start()
            from src.vla_fine_tuning.training_runtime import runtime

            settings["save_reserve_seconds"] = request["reserve"]
            try:
                runtime(settings, Path(request["out"]), request["mode"], request["batch"],
                        request["started"], request["deadline"], request["budget"],
                        Path(request["resume"]) if request["resume"] else None)
            finally:
                done.set()
        return
    with FileLock(root / ".gpu-supervisor.lock").acquire(timeout=0):
        with worker_lock.acquire(timeout=0):
            ledger = Ledger(training, settings)
        if args.command == "benchmark":
            benchmark(config, settings, root, ledger)
        else:
            train(config, settings, root, ledger, args.command == "resume")


if __name__ == "__main__":
    main()
