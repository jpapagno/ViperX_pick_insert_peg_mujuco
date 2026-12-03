"""Single-device training with LeRobot's native model, dataset, presets and saves."""
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import math
import os
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import monotonic

import numpy as np
import torch
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.train_utils import load_training_state, save_checkpoint
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.vla_fine_tuning.policy import (BASE_REPO, BASE_REVISION, BACKBONE_REPO, BACKBONE_REVISION,
                    CAMERAS, STATE, Policy, backbone_path, load_config, model_path,
                    read_json, snapshot, SmolVLAPolicy)
from src.vla_fine_tuning.train import atomic_json, append_jsonl

ACTION = "action"
MIB = 1024 ** 2
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inputs(settings, download=False, resume=None):
    require(version("lerobot") == "0.4.4", "Install requirements.txt")
    base = snapshot(BASE_REPO, BASE_REVISION, download=download,
                    files=["config.json", "model.safetensors"])
    backbone = backbone_path(download)
    config = load_config(model_path(resume) if resume else base, "cpu")
    if not resume:
        for name, value in settings["policy"].items():
            if name not in config.__dataclass_fields__:
                raise ValueError(f"Unknown SmolVLA option: {name}")
            setattr(config, name, value)
    config.push_to_hub = False
    config.use_amp = settings["precision"] == "bf16"
    root = Path(settings["dataset"]).resolve()
    info = read_json(root / "meta/info.json")
    dataset = LeRobotDataset(settings["dataset_repo"], root=root, video_backend="pyav",
                             delta_timestamps={ACTION: [i / info["fps"]
                                                        for i in config.action_delta_indices]})
    features = dataset_to_policy_features(dataset.features)
    config.input_features = {key: features[key] for key in (*CAMERAS, STATE)}
    config.output_features = {ACTION: features[ACTION]}
    metadata = {
        "pretrained_repo": BASE_REPO, "pretrained_revision": BASE_REVISION,
        "pretrained_path": str(base), "backbone_repo": BACKBONE_REPO,
        "backbone_revision": BACKBONE_REVISION, "backbone_path": str(backbone),
        "dataset": str(root), "dataset_repo": settings["dataset_repo"],
        "episodes": dataset.num_episodes, "timesteps": dataset.num_frames, "fps": dataset.fps,
        "versions": {p: version(p) for p in ("lerobot", "torch", "torchvision", "transformers",
                                             "huggingface-hub", "av", "datasets", "tensorboard",
                                             "safetensors", "accelerate", "mujoco", "numpy")},
        "torch_cuda": torch.version.cuda,
    }
    return base, config, dataset, metadata


def dataset_checks(dataset, chunk_size):
    root = dataset.root
    require(dataset.fps == 50, "Expected 50 Hz demonstrations")
    ids = read_json(root / "attempt_ids.json")
    require(len(ids) == len(set(ids)) == dataset.num_episodes, "Attempt index mismatch")
    require(len(dataset.hf_dataset) == dataset.num_frames, "Frame count mismatch")
    tasks = set()
    offset = 0
    for index, attempt_id in enumerate(ids):
        attempt = read_json(root.parent / "attempts" / f"{attempt_id}.json")
        require(attempt["success"] and attempt["included_in_training"]
                and attempt["peak_contact_force_N"] <= 15, f"Ineligible episode {attempt_id}")
        episode = dataset.meta.episodes[index]
        require(episode["dataset_from_index"] == offset, "Noncontiguous episode")
        offset += attempt["timesteps"]
        require(episode["dataset_to_index"] == offset, "Episode length mismatch")
        tasks.add(attempt["instruction"])
    require(offset == dataset.num_frames, "Episode total disagrees with metadata")
    require(tasks == set(dataset.meta.tasks.index) and
            all(any(hole in task.lower() for task in tasks) for hole in ("left", "middle", "right")),
            "Task vocabulary mismatch")
    for key in (STATE, ACTION):
        feature = dataset.features[key]
        require(feature["dtype"] == "float32" and tuple(feature["shape"]) == (7,)
                and feature["names"] == JOINTS, f"Unexpected feature {key}")
        stats = dataset.meta.stats[key]
        for name in ("mean", "std"):
            values = np.asarray(stats[name])
            require(values.shape == (7,) and np.isfinite(values).all()
                    and (name != "std" or (values > 0).all()), f"Invalid {key} {name}")
        require(0 <= float(stats["min"][-1]) <= float(stats["max"][-1]) <= 1,
                f"Invalid gripper range in {key}")
    for key in CAMERAS:
        feature = dataset.features[key]
        require(feature["dtype"] == "video" and tuple(feature["shape"]) == (480, 640, 3),
                f"Expected RGB frames in {key}")
    end = dataset.meta.episodes[0]["dataset_to_index"]
    for index in (0, end - 1, end, dataset.num_frames - 1):
        row = dataset[index]
        require(row["task"] in tasks and row[STATE].shape == (7,)
                and row[ACTION].shape == (chunk_size, 7)
                and torch.isfinite(row[ACTION]).all(), "Invalid decoded training item")
        episode_end = dataset.meta.episodes[int(row["episode_index"])]["dataset_to_index"]
        expected = (torch.arange(chunk_size) + index) >= episode_end
        require(torch.equal(row["action_is_pad"], expected), "Chunk crosses episode boundary")
        if expected.any():
            require(torch.equal(row[ACTION][1:], row[ACTION][0].expand_as(row[ACTION][1:])),
                    "Episode-end chunk was not clamped to the last target")
        for key in CAMERAS:
            image = row[key]
            require(image.shape == (3, 480, 640) and image.dtype == torch.float32
                    and 0 <= image.min() <= image.max() <= 1, f"Invalid RGB decode for {key}")
    return sorted(tasks)


def counts(model):
    named = list(model.named_parameters())
    trainable = [p for _, p in named if p.requires_grad]
    frozen = [(p, p._version) for _, p in named if not p.requires_grad]
    require(trainable and frozen and all(
        p.requires_grad == (not name.startswith("model.vlm_with_expert.vlm."))
        for name, p in named), "Unexpected expert, state projection, or backbone freeze mask")
    return trainable, frozen, {
        "trainable": sum(p.numel() for p in trainable),
        "frozen": sum(p.numel() for p, _ in frozen),
    }


def preflight(settings, out):
    base, config, dataset, metadata = inputs(settings, download=True)
    metadata["instructions"] = dataset_checks(dataset, config.chunk_size)
    model = SmolVLAPolicy.from_pretrained(base, config=config, strict=True)
    metadata["parameters"] = counts(model)[2]
    atomic_json(out / "preflight.json", metadata)
    print(metadata, flush=True)


class GpuSampler:
    def __init__(self):
        import pynvml as nvml

        self.nvml = nvml
        nvml.nvmlInit()
        self.handle = nvml.nvmlDeviceGetHandleByIndex(0)
        memory = nvml.nvmlDeviceGetMemoryInfo(self.handle)
        self.total_mib = memory.total / MIB
        self.baseline_mib = memory.used / MIB
        self.name = nvml.nvmlDeviceGetName(self.handle)
        self.peak_mib = self.baseline_mib
        self.latest = {}
        self.utilizations = []
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        nvml, handle = self.nvml, self.handle
        while not self.stop.is_set():
            used = nvml.nvmlDeviceGetMemoryInfo(handle).used / MIB
            utilization = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
            temperature = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
            try:
                power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000
            except nvml.NVMLError_NotSupported:
                power = None
            self.peak_mib = max(self.peak_mib, used)
            self.utilizations.append(utilization)
            self.latest = {"device_used_mib": used, "gpu_utilization_pct": utilization,
                           "gpu_temperature_c": temperature, "gpu_power_w": power}
            self.stop.wait(0.5)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()

    def metrics(self):
        return {
            **self.latest, "gpu": self.name, "gpu_total_mib": self.total_mib,
            "device_baseline_mib": self.baseline_mib, "device_peak_mib": self.peak_mib,
            "device_peak_increase_mib": self.peak_mib - self.baseline_mib,
            "cuda_allocated_mib": torch.cuda.memory_allocated() / MIB,
            "cuda_reserved_mib": torch.cuda.memory_reserved() / MIB,
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
            "gpu_average_utilization_pct": mean(self.utilizations) if self.utilizations else None,
        }


def save(directory, step, native, model, optimizer, scheduler, pre, post, metadata):
    from tempfile import mkdtemp

    directory.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(mkdtemp(prefix=".saving-", dir=directory.parent))
    start = monotonic()
    save_checkpoint(pending, step, native, model, optimizer, scheduler, pre, post)
    atomic_json(pending / "run_metadata.json", metadata)
    pending.rename(directory)
    return monotonic() - start


def runtime(settings, out, mode, batch_size, started, deadline, budget, resume=None):
    bench = mode == "benchmark"
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(2)
    base, config, dataset, metadata = inputs(settings, resume=resume)
    model = SmolVLAPolicy.from_pretrained(model_path(resume) if resume else base,
                                         config=config, strict=True)
    metadata["parameters"] = counts(model)[2]
    gpu = GpuSampler()
    try:
        return run_on_gpu(settings, out, bench, batch_size, started, deadline, budget, resume,
                          dataset, metadata, config, model, gpu)
    finally:
        gpu.close()


def run_on_gpu(settings, out, bench, batch_size, started, deadline, budget, resume,
               dataset, metadata, config, model, gpu):
    require(torch.cuda.device_count() == 1, "Expose exactly one CUDA device")
    free, total = torch.cuda.mem_get_info()
    allocator_mib = min(settings["allocator_limit_mib"], free / MIB - 384)
    require(allocator_mib > 1024, "Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(allocator_mib * MIB / total)
    amp = settings["precision"] == "bf16"
    require(not amp or torch.cuda.is_bf16_supported(), "Selected GPU lacks BF16 support")
    if amp:
        model.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
    model.to("cuda").train()
    # Record versions after device/dtype conversion. Optimizer receives only trainable tensors.
    trainable, frozen, _ = counts(model)
    config.device = "cuda"
    pre, post = make_pre_post_processors(config, dataset_stats=dataset.meta.stats)
    opt_config = config.get_optimizer_preset()
    scheduler_config = config.get_scheduler_preset()
    optimizer = opt_config.build(trainable)
    # A fixed native scheduler length prevents automatic warmup rescaling on resume.
    scheduler = scheduler_config.build(optimizer, scheduler_config.num_decay_steps)
    accumulation = settings["effective_batch_size"] // batch_size
    step = samples = 0
    if resume:
        step, _, _ = load_training_state(resume, optimizer, scheduler)
        samples = read_json(resume / "run_metadata.json")["samples_processed"]
    native = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=metadata["dataset_repo"], root=metadata["dataset"],
                              video_backend="pyav"),
        policy=config, optimizer=opt_config, scheduler=scheduler_config, batch_size=batch_size,
        num_workers=settings["workers"], seed=settings["seed"], steps=scheduler_config.num_decay_steps,
        output_dir=out, eval_freq=0, log_freq=settings["log_steps"],
    )
    metadata.update(batch_size=batch_size, gradient_accumulation=accumulation,
                    effective_batch_size=accumulation * batch_size, precision=settings["precision"],
                    pid=os.getpid(), parent_pid=os.getppid(), resume=str(resume) if resume else None)
    atomic_json(out / "run_metadata.json", metadata)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=settings["workers"], pin_memory=True,
                        persistent_workers=settings["workers"] > 0)
    batches = iter(loader)
    warmup = settings["benchmark_warmup_steps"]
    measured = []
    window = []
    smooth = None
    nonfinite = 0
    checkpoint_path = resume
    checkpoint_duration = 0.0
    last_save = monotonic()
    reserve = settings["save_reserve_seconds"]
    state = "running"
    writer = None if bench else SummaryWriter(str(out / "tensorboard"), flush_secs=10,
                                              purge_step=step + 1 if resume else None)

    def publish(row):
        if writer:
            for key, value in row.items():
                if isinstance(value, (int, float)) and key not in ("step", "pid"):
                    writer.add_scalar(key, value, step)
            writer.flush()
        append_jsonl(out / "metrics.jsonl", row)
        atomic_json(out / "training_status.json", row)
        print(f"step={step} loss={row['loss']:.4f} samples/s={row['samples_per_second']:.2f} "
              f"CUDA peak reserved={row['cuda_peak_reserved_mib']:.0f} MiB", flush=True)

    try:
        while True:
            now = monotonic()
            if (out / "stop.request").exists() or now >= deadline - reserve:
                state = "stopped" if (out / "stop.request").exists() else "budget_reached"
                break
            if bench and len(measured) >= settings["benchmark_measured_steps"]:
                break
            start = monotonic()
            data_time = loss_value = 0.0
            if bench and step == 0:
                witness = model.model.state_proj.weight
                before = witness.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                load_start = monotonic()
                try:
                    batch = next(batches)
                except StopIteration:
                    batches = iter(loader)
                    batch = next(batches)
                batch = pre(batch)
                # LeRobot 0.4.4's model uses a different key than its dataset.
                batch["actions_id_pad"] = batch["action_is_pad"].to("cuda")
                data_time += monotonic() - load_start
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    loss, details = model(batch)
                loss_value += details["loss"] / accumulation
                if not math.isfinite(loss_value):
                    nonfinite += 1
                    raise FloatingPointError("Nonfinite training loss")
                (loss / accumulation).backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, opt_config.grad_clip_norm)
            grad_norm = grad.item()
            if not math.isfinite(grad_norm):
                nonfinite += 1
                raise FloatingPointError("Nonfinite training gradient")
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            if bench and step == 0:
                require(not torch.equal(before, witness), "Optimizer did not update state projection")
                require(all(p.grad is None and p._version == v for p, v in frozen),
                        "Frozen pretrained parameters changed")
            step += 1
            samples += batch_size * accumulation
            smooth = loss_value if smooth is None else smooth * .95 + loss_value * .05
            timing = (monotonic() - start, data_time)
            window.append(timing)
            if bench and step > warmup:
                measured.append(timing)
            if not bench and (step == 10 or monotonic() - last_save >= settings["checkpoint_seconds"]):
                if monotonic() < deadline - 2 * reserve:
                    checkpoint_path = out / "checkpoints" / f"{step:08d}"
                    checkpoint_duration = save(checkpoint_path, step, native, model, optimizer,
                                               scheduler, pre, post,
                                               {**metadata, "samples_processed": samples,
                                                "budget": read_json(out / "gpu_budget.json")})
                    atomic_json(out / "latest_checkpoint.json",
                                {"path": checkpoint_path.relative_to(out).as_posix()})
                    last_save = monotonic()
            if step <= 3 or step % settings["log_steps"] == 0:
                seconds = mean(elapsed for elapsed, _ in window)
                now = monotonic()
                row = {
                    "state": state, "pid": os.getpid(), "step": step, "loss": loss_value,
                    "smoothed_loss": smooth, "learning_rate": optimizer.param_groups[0]["lr"],
                    "gradient_norm": grad_norm, "nonfinite_count": nonfinite,
                    "samples_processed": samples, "effective_batch_size": batch_size * accumulation,
                    "dataset_passes": samples / dataset.num_frames, "step_seconds": seconds,
                    "steps_per_second": 1 / seconds,
                    "samples_per_second": batch_size * accumulation / seconds,
                    "data_seconds": mean(data for _, data in window),
                    "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                    "checkpoint_seconds": checkpoint_duration, **gpu.metrics(),
                    **budget_status(budget, started, deadline, reserve, now, seconds),
                }
                require(max(row["cuda_peak_reserved_mib"], row["device_peak_increase_mib"])
                        <= settings["experiment_limit_mib"], "GPU memory guard exceeded")
                publish(row)
                window.clear()
        require(step > 0, "No optimizer step completed")
        if bench:
            require(len(measured) >= 5, "Too few measured steps within benchmark deadline")
        checkpoint_path = out / ("validation_checkpoint" if bench else "final") / f"{step:08d}"
        if not checkpoint_path.exists():
            checkpoint_duration = save(checkpoint_path, step, native, model, optimizer, scheduler,
                                       pre, post, {**metadata, "samples_processed": samples,
                                                   "budget": read_json(Path(settings["output"])
                                                                       / "training/gpu_budget.json")})
        if not bench:
            atomic_json(out / "latest_checkpoint.json",
                        {"path": checkpoint_path.relative_to(out).as_posix()})
            status = read_json(out / "training_status.json") if (out / "training_status.json").exists() else {}
            atomic_json(out / "training_status.json",
                        {**status, "step": step, "state": state, "checkpoint": str(checkpoint_path),
                         "samples_processed": samples, "checkpoint_seconds": checkpoint_duration,
                         **budget_status(budget, started, deadline, reserve, monotonic(),
                                         status.get("step_seconds", 1))})
            return
        # Restore on CPU, then run inference with only the saved dataset processors and observations.
        row = dataset[0]
        restored = Policy(checkpoint_path, device="cpu", execution_horizon=3)
        require(torch.equal(restored.model.model.state_proj.weight, witness.detach().cpu()),
                "Reloaded checkpoint weights disagree")
        recovered_opt = opt_config.build(p for p in restored.model.parameters() if p.requires_grad)
        recovered_scheduler = scheduler_config.build(recovered_opt, scheduler_config.num_decay_steps)
        recovered_step, _, _ = load_training_state(checkpoint_path, recovered_opt, recovered_scheduler)
        require(recovered_step == step and recovered_opt.state
                and recovered_scheduler.get_last_lr() == scheduler.get_last_lr(),
                "Optimizer, scheduler or step did not restore")
        del recovered_opt, recovered_scheduler
        observation = {STATE: row[STATE].numpy(), "task": row["task"]}
        for key in CAMERAS:
            observation[key] = row[key].mul(255).round().byte().permute(1, 2, 0).numpy()
        # CPU policy reload validates deployment independently of training's CUDA allocator.
        action = restored.act(observation)
        from src.demonstrator.environment import Environment

        env = Environment()
        env.reset()
        require(action.dtype == np.float32 and action.shape == (7,) and np.isfinite(action).all(),
                "Checkpoint inference returned invalid targets")
        env.step(action)
        seconds = mean(elapsed for elapsed, _ in measured)
        metrics = gpu.metrics()
        require(max(metrics["cuda_peak_reserved_mib"], metrics["device_peak_increase_mib"])
                <= settings["experiment_limit_mib"], "Benchmark exceeded VRAM allowance")
        atomic_json(out / "worker_result.json", {
            **metadata, **metrics, "optimizer_update_verified": True, "freeze_verified": True,
            "checkpoint_reload_verified": True, "inference_environment_verified": True,
            "validation_checkpoint": str(checkpoint_path), "warmup_steps": warmup,
            "measured_steps": len(measured), "seconds_per_step": seconds,
            "samples_per_second": batch_size * accumulation / seconds,
            "data_seconds": mean(data for _, data in measured),
            "checkpoint_seconds": checkpoint_duration,
        })
    except FloatingPointError:
        append_jsonl(out / "metrics.jsonl", {"state": "failed", "step": step,
                                              "nonfinite_count": nonfinite})
        raise
    finally:
        if writer:
            writer.close()


def budget_status(budget, started, deadline, reserve, now, seconds_per_step):
    elapsed = now - started
    part3 = budget["part3_seconds"] + elapsed
    trained = part3 - budget.get("evaluation_seconds", 0)
    assignment = trained + budget["other_training_seconds"] + budget.get("residual_seconds", 0)
    usable = max(0, deadline - now - reserve)
    return {
        "runtime_seconds": elapsed, "cumulative_gpu_hours": part3 / 3600,
        "remaining_part3_gpu_hours": max(0, budget["part3_limit_seconds"] - trained) / 3600,
        "remaining_assignment_gpu_hours": max(0, budget["assignment_limit_seconds"] - assignment) / 3600,
        "estimated_remaining_steps": int(usable / seconds_per_step),
        "estimated_completion": (datetime.now(timezone.utc) +
                                 timedelta(seconds=max(0, deadline - now))).isoformat(),
        "budget_percent_used": 100 * trained / budget["part3_limit_seconds"],
    }
