"""Run the paired SmolVLA checkpoint 00109477 action chunking evaluation."""
import argparse
import os
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic

from filelock import FileLock, Timeout
import yaml

from src.vla_fine_tuning.action_chunking_report import HORIZONS, group_path, journal, lease_times, publish
from src.vla_fine_tuning.evaluate_checkpoints import DEFAULT_SUITE, HOLES, TRAIN_CONFIG, checkpoint_step, launch_detached
from src.vla_fine_tuning.train import ROOT, Ledger, atomic_json, read_json, settings_from, supervise, timestamp

CAP = 1800
WORKER_MODULE = "src.vla_fine_tuning.action_chunking"


def status(root, training, state, active=None, error=None):
    counts = {str(h): len(journal(group_path(root, h))) for h in HORIZONS}
    spent = lease_times(root, training)
    atomic_json(root / "evaluation_status.json", {
        "state": state, "pid": os.getpid() if active is None else active["supervisor_pid"],
        "checkpoint": "00109477", "chunk_size": 50, "num_steps": 10,
        "active_horizon": active["info"]["execution_horizon"] if active else None,
        "worker_pid": os.getpid() if active else None,
        "episodes_completed": counts, "episodes_requested_per_horizon": 15,
        "combined_cap_seconds": CAP, "charged_seconds": sum(spent[h] or 0 for h in (5, 1)),
        "error": error,
    })


def prepare(root, training):
    baseline = group_path(root, 10)
    info = read_json(baseline / "group.json")
    checkpoint = training / "final/00109477"
    if checkpoint_step(checkpoint) != info["training_step"] or info["execution_horizon"] != 10:
        raise RuntimeError("Expected the completed h=10 baseline and checkpoint 00109477")
    config = read_json(checkpoint / "pretrained_model/config.json")
    if (config["chunk_size"], config["num_steps"], config["n_action_steps"]) != (50, 10, 10):
        raise RuntimeError("Unexpected configuration in the archived checkpoint")
    suite = yaml.safe_load(DEFAULT_SUITE.read_text(encoding="utf-8"))
    rows = journal(baseline)
    expected = {(h, s) for h in HOLES for s in range(suite["seed"], suite["seed"] + 5)}
    if len(rows) != 15 or {(row["target_hole"], row["seed"]) for row in rows} != expected:
        raise RuntimeError("The archived baseline must contain exactly the 15 paired scenes")
    scenes = [{key: row[key] for key in ("scene_id", "seed", "target_hole", "instruction", "x_mm",
                                         "y_mm", "scene_configuration")}
              for row in sorted(rows, key=lambda row: (row["seed"], HOLES.index(row["target_hole"])))]
    for scene in scenes:
        scene["representative"] = scene["seed"] == suite["seed"]
    manifest = {
        "checkpoint": str(checkpoint), "baseline": str(baseline),
        "horizons": list(HORIZONS), "chunk_size": 50, "num_steps": 10,
        "episodes_per_hole": 5, "control_hz": 50, "policy_noise_seed": "scene seed",
        "combined_gpu_budget_seconds": CAP, "scenes": scenes,
    }
    path = root / "evaluation_config.yaml"
    if path.exists() and yaml.safe_load(path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("The archived protocol differs from the existing ablation manifest")
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for h in (5, 1):
        directory = group_path(root, h)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "group.json", {**info, "checkpoint_path": str(checkpoint),
                                               "execution_horizon": h, "chunk_size": 50, "num_steps": 10})
        planned = {scene["scene_id"]: scene for scene in scenes}
        for row in journal(directory):
            spec = planned.get(row["scene_id"])
            if not spec or row["execution_horizon"] != h or any(row[k] != v for k, v in spec.items()):
                raise RuntimeError(f"Existing journal does not match the h={h} paired protocol")
    return checkpoint, scenes


def pause_and_acquire(lock, training):
    try:
        return lock.acquire(timeout=0)
    except Timeout:
        active = read_json(training / "gpu_budget.json").get("active", {})
        if active.get("stage") != "train":
            raise RuntimeError("Another GPU supervisor holds the lock")
    latest = training / read_json(training / "latest_checkpoint.json")["path"]
    if checkpoint_step(latest) is None:
        raise RuntimeError("The existing training recovery checkpoint is incomplete")
    (training / "stop.request").touch()
    guard = lock.acquire(timeout=180)
    try:
        recovery = training / read_json(training / "latest_checkpoint.json")["path"]
        progress = read_json(training / "training_status.json")
        if progress["state"] != "stopped" or checkpoint_step(recovery) != progress["step"]:
            raise RuntimeError("Training did not publish a complete checkpoint on pause")
        print(f"{timestamp()} Training paused at {recovery}", flush=True)
        return guard
    except BaseException:
        lock.release()
        raise


def allowance(root, training, data):
    elapsed = lease_times(root, training)
    additional = CAP - sum(elapsed[h] or 0 for h in (5, 1))
    part3 = data["part3_seconds"] + data.get("pipeline_evaluation_seconds", 0)
    assignment = part3 + data["other_training_seconds"] + data.get("residual_seconds", 0)
    return min(additional, data["part3_limit_seconds"] - part3,
               data["assignment_limit_seconds"] - assignment)


def run(root, training, config, settings):
    checkpoint, scenes = prepare(root, training)
    state, error = "incomplete", None
    try:
        with FileLock(ROOT / "output/pipeline/.pipeline.lock", timeout=0):
            lock = FileLock(training.parent / ".gpu-supervisor.lock")
            with pause_and_acquire(lock, training):
                try:
                    with FileLock(training.parent / ".gpu-worker.lock", timeout=0):
                        ledger = Ledger(training, settings)
                    publish(root, training)
                    status(root, training, "running")
                    for h in (5, 1):
                        directory = group_path(root, h)
                        pending = len(journal(directory)) < len(scenes)
                        videos = root / "videos" / f"h{h}"
                        missing_media = any(
                            not (videos / f"{scene['scene_id']}.mp4").is_file()
                            and (scene["representative"] or (videos / f"{scene['scene_id']}.npz").is_file())
                            for scene in scenes)
                        if not pending and not missing_media:
                            continue
                        # Leave headroom for the supervisor's process-tree shutdown and accounting.
                        seconds = allowance(root, training, ledger.data) - 2
                        print(f"{timestamp()} h={h} GPU allowance {seconds:.2f}s", flush=True)
                        if seconds <= 10:
                            break
                        code, elapsed = supervise(
                            "evaluate", config, directory, None, seconds, 5, ledger, worker_module=WORKER_MODULE,
                            extra_request={"action_chunking": True, "action_chunking_root": str(root),
                                           "evaluation": str(root.parent), "training": str(training),
                                           "checkpoint_path": str(checkpoint), "supervisor_pid": os.getpid(),
                                           "info": read_json(directory / "group.json"), "scenes": scenes,
                                           "rerun": False, "per_episode_report": False})
                        print(f"{timestamp()} h={h} charged {elapsed:.2f}s, worker exit {code}", flush=True)
                        if code not in (0, 124) and allowance(root, training, ledger.data) > 10:
                            raise RuntimeError(f"h={h} worker exited {code}. See {directory / 'evaluate.log'}")
                        if len(journal(directory)) < len(scenes):
                            break
                    if all(len(journal(group_path(root, h))) == len(scenes) for h in (5, 1)):
                        state = "completed"
                except Exception as exc:
                    state, error = "failed", str(exc)
                    raise
                finally:
                    publish(root, training)
                    status(root, training, state, error=error)
    except Timeout as exc:
        status(root, training, "blocked", error=str(exc))
        raise


def worker(request, settings):
    with FileLock(Path(request["training"]).parent / ".gpu-worker.lock", timeout=0):
        request["pid"] = os.getpid()
        done = Event()

        def watchdog():
            if not done.wait(max(0, request["deadline"] - monotonic() - 1)):
                os._exit(124)

        Thread(target=watchdog, daemon=True).start()
        try:
            from src.vla_fine_tuning.checkpoint_rollout import worker as rollout
            from src.insertion_learning.pipeline_worker import memory_guard

            root, training = Path(request["action_chunking_root"]), Path(request["training"])
            def update():
                publish(root, training)
                status(root, training, "running", request)

            status(root, training, "running", request)
            with memory_guard(settings["allocator_limit_mib"], settings["experiment_limit_mib"],
                              Path(request["out"])) as check:
                rollout({**request, "work": "checkpoint"}, settings, check, update)
        finally:
            done.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("_worker", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--log", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = args.config.resolve()
    settings = settings_from(config)
    training = ROOT / settings["output"] / "training"
    root = training.parent / "evaluation/action_chunking"
    root.mkdir(parents=True, exist_ok=True)
    if args._worker:
        worker(read_json(args.request), settings)
        return
    if args.log:
        sys.stdout = sys.stderr = args.log.open("a", encoding="utf-8", buffering=1)
    if args.detach:
        log = root / "evaluation.log"
        command = [sys.executable, "-u", "-m", WORKER_MODULE, "--config", str(config), "--log", str(log)]
        pid = launch_detached(command, log)
        atomic_json(root / "launch.json", {"pid": pid, "command": command, "launched": timestamp()})
        print(f"Launched PID {pid}. Log: {log}")
        return
    with FileLock(root / ".supervisor.lock", timeout=0):
        print(f"{timestamp()} Action chunking supervisor PID {os.getpid()}", flush=True)
        run(root, training, config, settings)


if __name__ == "__main__":
    main()
