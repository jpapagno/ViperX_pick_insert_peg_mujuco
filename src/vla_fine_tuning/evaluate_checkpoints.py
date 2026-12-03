"""Evaluate completed Part 3 checkpoints on paired, held-out nominal scenes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from threading import Event, Thread
from time import monotonic

from filelock import FileLock, Timeout
import yaml

from src.paths import TRAIN_CONFIG
from src.vla_fine_tuning.train import (ROOT, Ledger, atomic_json, read_json, settings_from, supervise,
                   timestamp)

DEFAULT_SUITE = ROOT / "docs/part3/evaluation_config.yaml"
WORKER_MODULE = "src.vla_fine_tuning.evaluate_checkpoints"
HOLES = ("left", "middle", "right")


def checkpoint_step(path):
    state = path / "training_state"
    weights = path / "pretrained_model"
    required = [
        *(state / name for name in ("training_step.json", "scheduler_state.json",
                                    "optimizer_param_groups.json", "optimizer_state.safetensors",
                                    "rng_state.safetensors")),
        *(weights / name for name in ("config.json", "model.safetensors",
                                      "policy_preprocessor.json", "policy_postprocessor.json")),
        path / "run_metadata.json",
    ]
    if path.name.startswith(".") or not all(p.is_file() and p.stat().st_size > 0 for p in required):
        return None
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        config = read_json(weights / name)
        if any(not (weights / step["state_file"]).is_file()
               for step in config["steps"] if "state_file" in step):
            return None
    return read_json(state / "training_step.json")["step"]


def discover(training):
    candidates = [*training.glob("checkpoints/*"), *training.glob("final/*")]
    paths = [path for path in candidates if path.is_dir() and checkpoint_step(path) is not None]
    return sorted(paths, key=lambda path: (checkpoint_step(path), path.parent.name))


def selected(args, suite, training):
    found = discover(training)
    if args.latest:
        return found[-1:] if found else []
    if args.all:
        return found
    paths = []
    for value in args.checkpoint or suite["initial_checkpoints"]:
        path = Path(value).resolve()
        if not path.is_dir():
            matching = [item for item in found if item.name == value]
            if matching:
                path = matching[-1]
        if not path.is_dir() or checkpoint_step(path) is None:
            raise ValueError(f"Checkpoint is missing or incomplete: {value}")
        paths.append(path)
    return list(dict.fromkeys(paths))


def compose_scenes(suite, count, dataset):
    attempts = dataset.parent / "attempts"
    tried = [read_json(path) for path in sorted(attempts.glob("*.json"))]
    if not tried:
        raise RuntimeError("Need existing demonstration attempt metadata to verify held-out scenes")
    training_seeds = {row["scene_seed"] for row in tried}
    positions = {(row["sampled_values"]["peg_start"]["x_mm"],
                  row["sampled_values"]["peg_start"]["y_mm"]) for row in tried}
    seed_start = suite["seed"]
    jitter = suite["nominal_peg_jitter_mm"]
    if jitter <= 0:
        raise ValueError("Positive peg micro-jitter is needed to hold scenes out from nominal training")
    scenes = []
    for hole in HOLES:
        for offset in range(count):
            seed = seed_start + offset
            rng = random.Random(seed)
            x, y = (round(rng.uniform(-jitter, jitter), 5) for _ in range(2))
            if seed in training_seeds or (x, y) in positions:
                raise RuntimeError(f"Validation scene {seed} overlaps a demonstration")
            scenes.append({"scene_id": f"{hole}-{seed}", "seed": seed, "target_hole": hole,
                           "instruction": f"Insert the peg into the {hole} hole.", "x_mm": x, "y_mm": y})
    return scenes


def group_info(checkpoint, metrics, horizon):
    meta = read_json(checkpoint / "run_metadata.json")
    step = checkpoint_step(checkpoint)
    saved = read_json(checkpoint / "pretrained_model/config.json")
    horizon = saved["n_action_steps"] if horizon is None else horizon
    if not 1 <= horizon <= saved["chunk_size"]:
        raise ValueError(f"Horizon must be in [1, {saved['chunk_size']}]")
    nearby = max((row for row in metrics if row["step"] <= step), key=lambda row: row["step"],
                 default={})
    learning_rate = read_json(checkpoint / "training_state/scheduler_state.json")["_last_lr"][0]
    budget = meta["budget"]
    return {
        "checkpoint": checkpoint.name, "checkpoint_path": str(checkpoint), "training_step": step,
        "training_gpu_hours": (budget["part3_seconds"] - budget["benchmark_seconds"]
                               - budget.get("evaluation_seconds", 0)) / 3600,
        "training_loss": nearby.get("loss"), "smoothed_training_loss": nearby.get("smoothed_loss"),
        "training_loss_logged_step": nearby.get("step"), "learning_rate": learning_rate,
        "dataset_passes": meta["samples_processed"] / meta["timesteps"], "execution_horizon": horizon,
    }


def launch_detached(command, log):
    if os.name == "nt":
        # WMI starts the independent process from its service, outside the caller's process tree.
        env = {**os.environ, "VIPERX_DETACHED_COMMAND": subprocess.list2cmdline(command),
               "VIPERX_DETACHED_DIRECTORY": str(ROOT)}
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
            "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
            "-Property @{ShowWindow=[uint16]0}; "
            "$p=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
            "@{CommandLine=$env:VIPERX_DETACHED_COMMAND; "
            "CurrentDirectory=$env:VIPERX_DETACHED_DIRECTORY; ProcessStartupInformation=$s}; "
            "if ($p.ReturnValue -ne 0) { throw ('Win32_Process.Create: ' + $p.ReturnValue) }; "
            "$p.ProcessId"], env=env, check=True, capture_output=True, text=True)
        return int(result.stdout.strip())
    with log.open("a", encoding="utf-8") as stream:
        return subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def verify_recovery(checkpoint):
    import torch
    from lerobot.utils.train_utils import load_training_state
    from src.vla_fine_tuning.policy import Policy

    if torch.cuda.is_available():
        raise RuntimeError("Run CPU recovery validation with CUDA_VISIBLE_DEVICES=-1")
    torch.set_num_threads(2)
    step = checkpoint_step(checkpoint)
    policy = Policy(checkpoint, device="cpu")
    config = policy.model.config
    optim = config.get_optimizer_preset().build(p for p in policy.model.parameters() if p.requires_grad)
    preset = config.get_scheduler_preset()
    schedule = preset.build(optim, preset.num_decay_steps)
    recovered, _, _ = load_training_state(checkpoint, optim, schedule)
    state = read_json(checkpoint / "training_state/scheduler_state.json")
    if (recovered != step or schedule.last_epoch != step or not optim.state
            or schedule.get_last_lr() != state["_last_lr"]
            or [group["lr"] for group in optim.param_groups] != state["_last_lr"]):
        raise RuntimeError("Checkpoint recovery did not preserve optimizer step and scheduler state")
    print(f"CPU recovery verified at step {step}, LR {schedule.get_last_lr()[0]:.8g}", flush=True)


def assessment(out, training, settings, metrics):
    from src.vla_fine_tuning.checkpoint_report import atomic_text

    if not metrics:
        return
    latest = metrics[-1]
    base = read_json(training / "run_metadata.json")
    bench = read_json(training.parent / "benchmark/benchmark_results.json")
    policy = settings["policy"]
    decay = policy["scheduler_decay_steps"]
    planned = bench["estimated_steps"]
    warmup = next((row for row in metrics if row["step"] >= policy["scheduler_warmup_steps"]),
                  metrics[0])
    mid = min(metrics, key=lambda row: abs(row["step"] - 25000))
    (out / "plots").mkdir(parents=True, exist_ok=True)
    atomic_text(out / "training_assessment.md",
        "# Intermediate training assessment\n\n"
        f"- Smoothed training loss moved from {warmup['smoothed_loss']:.4g} at step "
        f"{warmup['step']:,} to {latest['smoothed_loss']:.4g} at logged step {latest['step']:,}. "
        f"The latest recorded nonfinite count is {latest['nonfinite_count']}. "
        "Flow-matching loss measures fit to demonstrations. Closed-loop evaluation measures task performance.\n"
        f"- AdamW warms up for {policy['scheduler_warmup_steps']} steps to {policy['optimizer_lr']:.1g}, "
        f"then decays on the native cosine schedule to 2.5e-6 at step {decay:,}. "
        f"Step {mid['step']:,} logged {mid['learning_rate']:.4g}. "
        f"The benchmark projected {planned:,} steps, so about {100 * (1 - decay / planned):.0f}% "
        "of optimizer updates would use the floor. The schedule decays early relative to the seven-hour run. "
        "This evaluation preserves the existing scheduler state.\n"
        f"- The loader shuffles all {base['timesteps']:,} eligible frames without replacement per pass, "
        f"with a batch of {base['effective_batch_size']} and an incomplete last batch dropped. "
        "Each item samples a 50-action forward window within its episode and masks padded actions. "
        "Resume restores RNG but starts a fresh shuffled pass.\n"
        f"- {base['parameters']['trainable']:,} expert and projection parameters train. "
        f"{base['parameters']['frozen']:,} vision-language backbone parameters are frozen. "
        "Checkpoints include ViperX state/action means and standard deviations. "
        "RGB front/wrist inputs use native 512×512 aspect-preserving padding and conversion to [-1, 1].\n"
        f"- Logged CUDA reserved peak is {latest['cuda_peak_reserved_mib']:.0f} MiB. "
        "Device-wide telemetry includes other Windows workloads. The common ledger charges elapsed single-GPU "
        "lease time, records evaluation within Part 3 and protects the five-hour reserve.\n")


def train_state(root):
    path = root / "gpu_budget.json"
    return read_json(path).get("active", {}) if path.exists() else {}


def run(args, config, settings, suite, training, out):
    from src.vla_fine_tuning.checkpoint_report import json_lines, regenerate

    metrics = [row for row in json_lines(training / "metrics.jsonl") if "smoothed_loss" in row]
    assessment(out, training, settings, metrics)
    if args.report:
        regenerate(out, training)
        return
    paths = selected(args, suite, training)
    scenes = compose_scenes(suite, args.episodes or suite["episodes_per_hole"], ROOT / settings["dataset"])
    groups = []
    for checkpoint in paths:
        info = group_info(checkpoint, metrics, args.horizon)
        key = sha256(json.dumps([str(checkpoint), suite["seed"], suite["nominal_peg_jitter_mm"]])
                     .encode()).hexdigest()[:10]
        directory = out / "runs" / f"{checkpoint.name}-h{info['execution_horizon']}-{key}"
        pending = any(not (directory / "episodes" / f"{spec['scene_id']}.json").exists()
                      for spec in scenes)
        video_dir = out / "videos" / checkpoint.name / directory.name
        if args.rerun or pending or any(video_dir.glob("*.npz")):
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / "group.json", info)
            groups.append((checkpoint, info, directory))
    if not groups:
        regenerate(out, training)
        print("All selected episodes are already complete.", flush=True)
        return
    cap = args.gpu_budget_seconds or suite["gpu_budget_seconds"]
    current_budget = read_json(training / "gpu_budget.json")
    if current_budget.get("evaluation_seconds", 0) >= cap - 10:
        raise RuntimeError("No evaluation allowance remains under the selected cumulative limit")
    atomic_json(out / "scene_manifest.json", scenes)
    (out / "evaluation_config.yaml").write_text(yaml.safe_dump({
        **suite, "episodes_per_hole": args.episodes or suite["episodes_per_hole"],
        "gpu_budget_seconds": cap, "execution_horizon_override": args.horizon,
        "checkpoints": [str(path) for path, _, _ in groups],
    }), encoding="utf-8")
    part3 = training.parent
    lock = FileLock(part3 / ".gpu-supervisor.lock")
    worker_lock = FileLock(part3 / ".gpu-worker.lock")
    resume = None
    pause_requested = False
    error = None
    try:
        try:
            guard = lock.acquire(timeout=0)
        except Timeout:
            active = train_state(training)
            if not args.pause_training or active.get("stage") != "train":
                raise RuntimeError("GPU supervisor is busy. Use --pause-training for an active training run.")
            latest = training / read_json(training / "latest_checkpoint.json")["path"]
            if checkpoint_step(latest) is None:
                raise RuntimeError("Training recovery checkpoint is not complete")
            pause_requested = True
            (training / "stop.request").touch()
            print(f"{timestamp()} Requested checkpointed training pause.", flush=True)
            guard = lock.acquire(timeout=180)
        with guard:
            with worker_lock.acquire(timeout=0):
                ledger = Ledger(training, settings)
            if pause_requested:
                status = read_json(training / "training_status.json")
                checkpoint = training / read_json(training / "latest_checkpoint.json")["path"]
                step = checkpoint_step(checkpoint)
                if status.get("state") != "stopped" or step != status.get("step"):
                    raise RuntimeError("Training did not publish a verified graceful-stop checkpoint")
                resume = checkpoint
                print(f"{timestamp()} Training paused at step {step}.", flush=True)
            for checkpoint, info, directory in groups:
                seconds = min(ledger.remaining(), cap - ledger.data.get("evaluation_seconds", 0), 900)
                if seconds <= 10:
                    break
                code, elapsed = supervise("evaluate", config, directory, None, seconds, 5, ledger,
                    worker_module=WORKER_MODULE, extra_request={"evaluation": str(out), "training": str(training),
                    "checkpoint_path": str(checkpoint), "info": info, "scenes": scenes,
                    "rerun": args.rerun, "supervisor_pid": os.getpid()})
                print(f"{timestamp()} {checkpoint.name} GPU allocation {elapsed:.2f}s, exit {code}.",
                      flush=True)
                regenerate(out, training)
                if code not in (0, 124) and cap - ledger.data.get("evaluation_seconds", 0) > 10:
                    raise RuntimeError(f"Evaluation worker failed, see {directory / 'evaluation.log'}")
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        resume_pid = None
        if resume is not None:
            print(f"{timestamp()} Resuming original training from {resume}.", flush=True)
            resume_pid = launch_detached([sys.executable, "-u", "-m", "src.vla_fine_tuning.train", "resume",
                                          "--config", str(config), "--supervisor-log",
                                          str(training / "supervisor.log")], training / "supervisor.log")
        budget = read_json(training / "gpu_budget.json")
        atomic_json(out / "gpu_budget.json", {**budget, "shared_ledger": str(training / "gpu_budget.json")})
        completed = sum((directory / "episodes" / f"{spec['scene_id']}.json").is_file()
                        for _, _, directory in groups for spec in scenes)
        atomic_json(out / "evaluation_status.json", {
            "state": "failed" if error else ("completed" if completed == len(groups) * len(scenes)
                                             else "partial"),
            "pid": os.getpid(), "completed_episodes": completed, "requested_episodes": len(groups) * len(scenes),
            "resume_pid": resume_pid, "resume_checkpoint": str(resume) if resume else None,
            "evaluation_gpu_hours": budget.get("evaluation_seconds", 0) / 3600,
            "remaining_assignment_gpu_hours": (budget["assignment_limit_seconds"] - budget["part3_seconds"]
                                               - budget["other_training_seconds"]) / 3600,
            "error": error,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--checkpoint", action="append")
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--latest", action="store_true")
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--episodes", type=int, help="Number per hole")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--gpu-budget-seconds", type=float, help="Cumulative evaluation allowance")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--pause-training", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--check-recovery", action="store_true")
    parser.add_argument("--supervisor-log", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("_worker", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.gpu_budget_seconds is not None and args.gpu_budget_seconds <= 10:
        parser.error("--gpu-budget-seconds must exceed 10 seconds")
    config = args.config.resolve()
    suite = yaml.safe_load(args.suite.read_text(encoding="utf-8"))
    settings = settings_from(config)
    os.chdir(ROOT)
    part3 = (ROOT / settings["output"]).resolve()
    training, out = part3 / "training", part3 / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    if args.supervisor_log:
        sys.stdout = sys.stderr = args.supervisor_log.open("a", encoding="utf-8", buffering=1)
    if args._worker:
        request = read_json(args.request)
        request["pid"] = os.getpid()
        with FileLock(part3 / ".gpu-worker.lock").acquire(timeout=0):
            done = Event()

            def watchdog():
                if not done.wait(max(0, request["deadline"] - monotonic() - 1)):
                    os._exit(124)

            Thread(target=watchdog, daemon=True).start()
            try:
                from src.vla_fine_tuning.checkpoint_rollout import worker

                worker(request, settings)
            finally:
                done.set()
        return
    if args.check_recovery:
        for path in selected(args, suite, training):
            verify_recovery(path)
        return
    if args.detach:
        log = out / "evaluation.log"
        command = [sys.executable, "-u", "-m", WORKER_MODULE,
                   *(arg for arg in sys.argv[1:] if arg != "--detach"),
                   "--supervisor-log", str(log)]
        pid = launch_detached(command, log)
        atomic_json(out / "evaluation_launch.json", {"launcher_pid": pid, "command": command, "at": timestamp()})
        print(f"Detached evaluation launcher PID {pid}")
        return
    with FileLock(out / ".evaluation.lock").acquire(timeout=0):
        run(args, config, settings, suite, training, out)


if __name__ == "__main__":
    main()
