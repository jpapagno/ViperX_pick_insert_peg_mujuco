"""GPU worker entry point for exclusive bounded pipeline leases."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from filelock import FileLock

from src.vla_fine_tuning.train import ROOT, atomic_json, read_json, settings_from


@contextmanager
def memory_guard(allocator_mib, experiment_mib, output=None):
    import torch
    from src.vla_fine_tuning.training_runtime import GpuSampler, MIB

    sampler = GpuSampler()
    try:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA device")
        free, total = torch.cuda.mem_get_info()
        cap = min(allocator_mib * MIB, free - 384 * MIB)
        if cap < 1024 * MIB:
            raise RuntimeError("Insufficient free memory on the single GPU")
        torch.cuda.set_per_process_memory_fraction(cap / total)
        torch.cuda.reset_peak_memory_stats()

        def check():
            metrics = sampler.metrics()
            peak = max(metrics["cuda_peak_reserved_mib"], metrics["device_peak_increase_mib"])
            if output is not None:
                atomic_json(output / "memory.json", {**metrics, "allocator_limit_mib": cap / MIB,
                            "experiment_limit_mib": experiment_mib, "observed_within_limit": peak <= experiment_mib})
            if peak > experiment_mib:
                raise RuntimeError("GPU memory guard exceeded. Check CUDA reserved peak and device-wide delta.")

        yield check
        torch.cuda.synchronize()
        check()
    finally:
        sampler.close()


def work(request, settings, check):
    output = Path(request["out"])
    remaining = lambda: monotonic() < request["deadline"] - request["reserve"] and not (
        output / "stop.request").exists()
    if request["work"] == "checkpoint":
        from src.vla_fine_tuning.checkpoint_rollout import worker

        worker(request, settings, check)
    elif request["work"] == "stress":
        from src.vla_fine_tuning.policy import Policy
        from src.stress_testing.stress_test import evaluate, export_examples

        policy = Policy(request["base"], execution_horizon=request["horizon"],
                        residual_checkpoint=request.get("residual"), final=False)
        rows = evaluate(request["scenes"], output, policy, remaining=remaining,
                        media=request.get("media", True), memory_check=check)
        atomic_json(output / "progress.json", {"completed": len(rows),
                    "planned": len(request["scenes"]),
                    "pending_conditions": sum(bool(row.get("pending")) for row in request["scenes"])})
        if request.get("media", True):
            export_examples(output, remaining)
    else:
        from src.insertion_learning.residual import train

        train(request, remaining, check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["_worker"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    settings = settings_from(args.config)
    root = ROOT / settings["output"]
    with FileLock(root / ".gpu-worker.lock", timeout=0):
        request = read_json(args.request)
        request["supervisor_pid"] = request.get("supervisor_pid", os.getppid())
        done = Event()

        def watchdog():
            if not done.wait(max(0, request["deadline"] - monotonic() - 1)):
                os._exit(124)

        Thread(target=watchdog, daemon=True).start()
        try:
            import torch

            torch.set_num_threads(2)
            with memory_guard(settings["allocator_limit_mib"], settings["experiment_limit_mib"],
                              Path(request["out"])) as check:
                work(request, settings, check)
        finally:
            done.set()


if __name__ == "__main__":
    main()
