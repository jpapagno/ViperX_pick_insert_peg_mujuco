"""Run paired checkpoint episodes using the shared learned policy and scorer."""
from pathlib import Path
from statistics import mean
from time import monotonic

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from src.vla_fine_tuning.checkpoint_report import HOLES, regenerate
from src.stress_testing.evaluate import EpisodeScore, learned_trial
from src.demonstrator.environment import Environment
from src.vla_fine_tuning.policy import Policy
from src.episode_generation.randomization import sample_variation
from src.vla_fine_tuning.train import atomic_json, read_json

VIDEO_STRIDE = 5


class RolloutScore(EpisodeScore):
    def __init__(self, env, target):
        super().__init__(env, target)
        self.target_idx = HOLES.index(target)
        self.tcp = env.data.site("tcp")
        self.peg = env.data.body("peg")
        self.relative_at_lift = None
        self.slip = False
        self.aligned = False
        self.final_depth = 0.0
        self.closest_xy_mm = None
        self.closest_tilt_deg = None
        self.approached = False
        self.near_wrong_hole = False
        self.rim_contact = False
        self.insertion_min_xy_mm = None
        self.approach_tilt_deg = None

    def update(self):
        super().update()
        i = self.target_idx
        distance = np.linalg.norm(self.holes[i, :2] - self.peg_tip[:2])
        depth = self.holes[i, 2] - self.peg_tip[2]
        clearance = self.env.scene["radial_clearance_mm"][self.target] / 1000
        upright = self.peg.xmat.reshape(3, 3)[2, 2] >= np.cos(np.deg2rad(5))
        self.final_depth = depth if distance <= self.peg_radius + clearance and depth >= .002 else 0.0
        self.aligned |= self.lifted and upright and distance <= clearance and depth >= -.015
        if self.lifted and not self.dropped:
            distances = np.linalg.norm(self.holes[:, :2] - self.peg_tip[:2], axis=1)
            depths = self.holes[:, 2] - self.peg_tip[2]
            self.near_wrong_hole |= any(j != i and d <= self.peg_radius and -.015 <= depths[j] < .020
                                        for j, d in enumerate(distances))
            self.approached |= distance <= 2 * self.peg_radius
            if depth >= -.015 and distance <= 2 * self.peg_radius + .005:
                closest = float(distance * 1000)
                tilt = float(np.degrees(np.arccos(np.clip(self.peg.xmat[8], -1, 1))))
                if self.approach_tilt_deg is None:
                    self.approach_tilt_deg = tilt
                if depth >= 0 and (self.insertion_min_xy_mm is None or closest < self.insertion_min_xy_mm):
                    self.insertion_min_xy_mm = closest
                if self.closest_xy_mm is None or closest < self.closest_xy_mm:
                    self.closest_xy_mm, self.closest_tilt_deg = closest, tilt
                self.rim_contact |= self.env.interval_peak_contact_force_n >= 1 and depth <= .005
        if self.lifted and self.depths.max() < .002 and not self.dropped:
            relative = self.tcp.xmat.reshape(3, 3).T @ (self.peg.xpos - self.tcp.xpos)
            if self.relative_at_lift is None:
                self.relative_at_lift = relative
            self.slip |= np.linalg.norm(relative - self.relative_at_lift) > .002

    def result(self):
        shared = super().result()
        inserted = bool(self.depths[self.target_idx] >= .020)
        failure = None
        if not shared["success"]:
            if shared["failure_mode"] == "wrong_hole":
                failure = "wrong_hole"
            elif not self.lifted:
                failure = "grasp"
            elif self.dropped:
                failure = "transport_drop"
            elif not self.aligned:
                failure = "alignment"
            else:
                failure = "insertion" if not inserted else "post_insertion_force"
        return {**shared, "grasp_success": bool(self.lifted), "peg_slip": bool(self.slip),
                "peg_drop": bool(self.dropped), "peg_slip_or_drop": bool(self.slip or self.dropped),
                "alignment_success": bool(self.aligned), "insertion_success": inserted,
                "final_insertion_depth_mm": float(self.final_depth * 1000),
                "max_insertion_depth_mm": float(self.depths[self.target_idx] * 1000),
                "lateral_alignment_error_mm": self.closest_xy_mm,
                "peg_orientation_error_deg": self.closest_tilt_deg,
                "force_limit_violation": bool(self.env.force_limit_exceeded),
                "failure_stage": failure, "termination_reason": (
                    "force_limit_exceeded" if self.env.force_limit_exceeded else "episode_timeout")}


def video_requested(directory, scene_id, target, success):
    existing = [read_json(path) for path in directory.glob(f"{target}-*.json")]
    return (any(row["scene_id"] == scene_id for row in existing) or
            not any(row["success"] == success for row in existing))


def render_video(env, renderer, options, directory, row, trace, remaining):
    directory.mkdir(parents=True, exist_ok=True)
    name = row["scene_id"]
    path = directory / f"{name}.mp4"
    pending = path.with_suffix(".partial.mp4")
    with av.open(str(pending), "w") as container:
        stream = container.add_stream("libx264", rate=50 // VIDEO_STRIDE)
        stream.width, stream.height, stream.pix_fmt = 640, 480, "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "20", "threads": "1"}
        for tick, qpos, depth, force, *alignment in trace:
            if not remaining():
                return None
            env.data.qpos[:] = qpos
            env.data.time = tick / 50
            mujoco.mj_kinematics(env.model, env.data)
            mujoco.mj_camlight(env.model, env.data)
            renderer.update_scene(env.data, camera="front", scene_option=options)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 640, 48), fill="black")
            verdict = "SUCCESS" if row["success"] else f"FAILURE: {row['failure_mode']}"
            horizon = row.get("execution_horizon")
            horizon_label = f" | h={horizon}" if horizon is not None else ""
            draw.text((8, 7), f"{row['checkpoint']}{horizon_label} | {row['target_hole']} | {verdict}", fill="white")
            detail = (f" | XY {alignment[0]:.2f} mm | Tilt {alignment[1]:.1f} deg"
                      if alignment else "")
            if len(alignment) == 3:
                gate = row["gate_activation_s"]
                detail = f" | {row.get('control_label', 'RL')} {'ON' if alignment[2] else 'OFF'}"
                if gate is not None:
                    detail += f" | First enabled {gate:.2f}s"
            draw.text((8, 25), f"Step {tick:04d} ({tick / 50:05.2f}s) | "
                      f"Depth {depth:05.1f} mm | Force {force:05.1f} N{detail}", fill="white")
            container.mux(stream.encode(av.VideoFrame.from_image(frame)))
        container.mux(stream.encode())
    pending.replace(path)
    atomic_json(directory / f"{name}.json", {"scene_id": name, "success": row["success"]})
    return str(path)


def worker(request, settings, memory_check=lambda: None, publish=None):
    group = Path(request["out"])
    root = Path(request["evaluation"])
    training = Path(request["training"])
    info = request["info"]
    ablation = request.get("action_chunking", False)
    remaining = lambda: monotonic() < request["deadline"] - 5 and not (group / "stop.request").exists()
    torch.set_num_threads(2)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Evaluation requires exactly one visible CUDA device")
    free, total = torch.cuda.mem_get_info()
    cap = min(settings["allocator_limit_mib"] * 1024 ** 2, free - 384 * 1024 ** 2)
    if cap <= 1024 ** 3:
        raise RuntimeError("Insufficient CUDA memory for checkpoint evaluation")
    if request.get("work") != "checkpoint":
        torch.cuda.set_per_process_memory_fraction(cap / total)
    policy = Policy(request["checkpoint_path"], execution_horizon=info["execution_horizon"],
                    residual_checkpoint=request.get("residual"))
    gated = policy.residual is not None and policy.residual.gate is not None
    if ablation:
        cfg = policy.model.config
        actual = (cfg.chunk_size, cfg.num_steps, cfg.n_action_steps)
        if actual != (50, 10, info["execution_horizon"]):
            raise RuntimeError(f"Unexpected loaded policy configuration: {actual}")
        print(f"Loaded {request['checkpoint_path']} chunk_size={actual[0]} "
              f"num_steps={actual[1]} n_action_steps={actual[2]}", flush=True)
    env = Environment()
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    episodes = group / "episodes"
    episodes.mkdir(exist_ok=True)
    videos = (Path(request["action_chunking_root"]) / "videos" / f"h{info['execution_horizon']}"
              if ablation else root / "videos" / info["checkpoint"] / group.name)
    media = request.get("media", True)
    with mujoco.Renderer(env.model, height=480, width=640) as renderer:
        def render_saved(trace_path):
            destination = episodes / f"{trace_path.stem}.json"
            if not destination.exists() or not remaining():
                return
            row = read_json(destination)
            env.reset(row["scene_configuration"])
            with np.load(trace_path) as saved:
                trace = [(int(values[0]), q, *values[1:]) for q, values
                         in zip(saved["qpos"], saved["telemetry"])]
            video = render_video(env, renderer, options, videos, row, trace, remaining)
            if video:
                atomic_json(destination, {**row, "video": video})
                if not ablation:
                    trace_path.unlink()

        if ablation:
            for spec in request["scenes"]:
                path = videos / f"{spec['scene_id']}.npz"
                if path.exists() and not path.with_suffix('.mp4').exists():
                    render_saved(path)
        for spec in request["scenes"]:
            destination = episodes / f"{spec['scene_id']}.json"
            if (destination.exists() and not request["rerun"]) or not remaining():
                continue
            atomic_json(group / "episode_status.json" if ablation else root / "evaluation_status.json", {
                "state": "evaluating", "pid": request["supervisor_pid"], "worker_pid": request.get("pid"),
                "checkpoint": info["checkpoint"], "episode": spec["scene_id"],
                "completed_for_checkpoint": len(list(episodes.glob("*.json"))),
                "requested_for_checkpoint": len(request["scenes"]),
            })
            start = monotonic()
            variation = {"target_hole": spec["target_hole"],
                         "peg_start": {"x_mm": spec["x_mm"], "y_mm": spec["y_mm"]}}
            scene, target = ((spec["scene_configuration"], spec["target_hole"]) if ablation
                             else sample_variation(variation, spec["seed"], root))
            env.reset(scene)
            scorer = RolloutScore(env, target)
            env.on_step = scorer.update
            premature = []
            was_enabled = False

            def audit_gate(_):
                from src.insertion_learning.insertion_gate import premature_activation

                nonlocal was_enabled
                controller = policy.residual
                if controller.enabled and not was_enabled and premature_activation(scorer):
                    premature.append(round(env.data.time, 4))
                if not controller.enabled or request.get("validate_gate"):
                    np.testing.assert_array_equal(controller.previous_residual, np.zeros(6))
                was_enabled = controller.enabled

            if gated:
                env.before_action = audit_gate
            torch.manual_seed(spec["seed"])
            chunk, queue = [], []
            trace = [(0, env.data.qpos.copy(), 0.0, 0.0)]
            intervals = []
            record_video = ablation and (spec["representative"] or (
                Path(request["action_chunking_root"]) / "record_all_videos").is_file())
            gate_video = gated and request.get("gate_videos") and spec["seed"] == request["scenes"][0]["seed"]
            record_video = record_video or gate_video
            if record_video:
                print(f"Recording h={info['execution_horizon']} {spec['scene_id']}", flush=True)

            def capture(tick):
                distance = np.linalg.norm(scorer.holes[scorer.target_idx, :2] - scorer.peg_tip[:2])
                tilt = np.degrees(np.arccos(np.clip(scorer.peg.xmat[8], -1, 1)))
                frame = (tick, env.data.qpos.copy(), scorer.final_depth * 1000,
                         env.interval_peak_contact_force_n, distance * 1000, tilt)
                return (*frame, policy.residual.enabled if tick else False) if gate_video else frame

            if record_video:
                trace = [capture(0)]

            def on_action(replan, elapsed):
                (chunk if replan else queue).append(elapsed * 1000)
                tick = len(chunk) + len(queue)
                if ablation and replan != ((tick - 1) % info["execution_horizon"] == 0):
                    raise RuntimeError(f"Unexpected queue behavior on action {tick}")
                if tick % 50 == 0:
                    memory_check()
                if (record_video or media and not ablation) and (
                        tick % VIDEO_STRIDE == 0 or env.force_limit_exceeded):
                    trace.append(capture(tick) if record_video else (
                        tick, env.data.qpos.copy(), scorer.final_depth * 1000,
                        env.interval_peak_contact_force_n))

            ticks = learned_trial(env, policy, spec["instruction"], renderer, options,
                                  on_action=on_action, should_continue=remaining, stop_on_force=True,
                                  on_control_interval=intervals.append if ablation else None)
            if ticks is None:
                break
            row = {**info, **spec, **scorer.result(), "scene_configuration": scene, "timesteps": ticks,
                   "chunk_latencies_ms": chunk, "queue_latencies_ms": queue,
                   "mean_chunk_latency_ms": mean(chunk) if chunk else None,
                   "mean_queue_latency_ms": mean(queue) if queue else None,
                   "p95_chunk_latency_ms": float(np.percentile(chunk, 95)) if chunk else None,
                   "p95_queue_latency_ms": float(np.percentile(queue, 95)) if queue else None,
                   "episode_wall_seconds": monotonic() - start}
            if gated:
                row.update(policy.residual.gate_metrics(), premature_gate_activations_s=premature)
            if ablation:
                row.update(chunk_size=50, num_steps=10, policy_noise_seed=spec["seed"],
                           chunks_generated=len(chunk),
                           min_insertion_lateral_error_mm=scorer.insertion_min_xy_mm,
                           approach_tilt_deg=scorer.approach_tilt_deg,
                           control_intervals=len(intervals),
                           control_deadline_misses=sum(value > env.control_dt for value in intervals),
                           control_mean_ms=1000 * mean(intervals),
                           control_p95_ms=1000 * float(np.percentile(intervals, 95)))
            if record_video:
                videos.mkdir(parents=True, exist_ok=True)
                trace_path = videos / f"{spec['scene_id']}.npz"
                pending_trace = trace_path.with_suffix(".partial.npz")
                np.savez_compressed(pending_trace, qpos=np.stack([item[1] for item in trace]),
                                    telemetry=np.array([(t, *values) for t, _, *values in trace]))
                pending_trace.replace(trace_path)
            atomic_json(destination, row)
            print(f"{info['checkpoint']} {spec['scene_id']} success={row['success']} "
                  f"termination={row['termination_reason']}", flush=True)
            if publish is not None:
                publish()
            if record_video:
                render_saved(trace_path)
            if media and not ablation and video_requested(videos, spec["scene_id"], target, row["success"]):
                # A compact trace lets a later invocation recover a video interrupted by the budget.
                videos.mkdir(parents=True, exist_ok=True)
                trace_path = videos / f"{spec['scene_id']}.npz"
                pending_trace = trace_path.with_suffix(".partial.npz")
                np.savez_compressed(pending_trace, qpos=np.stack([item[1] for item in trace]),
                                    telemetry=np.array([(t, d, f) for t, _, d, f in trace]))
                pending_trace.replace(trace_path)
                video = (render_video(env, renderer, options, videos, row, trace, remaining)
                         if remaining() else None)
                if video:
                    row["video"] = video
                    atomic_json(destination, row)
                    trace_path.unlink()
            if request.get("per_episode_report", True):
                regenerate(root, training)
                atomic_json(root / "gpu_budget.json",
                            {**read_json(training / "gpu_budget.json"),
                             "shared_ledger": str(training / "gpu_budget.json")})
        # Finish previously selected videos when there is time after the episode queue.
        for trace_path in (() if ablation else videos.glob("*.npz")):
            if ".partial." in trace_path.name or not remaining():
                continue
            destination = episodes / f"{trace_path.stem}.json"
            row = read_json(destination)
            env.reset(row["scene_configuration"])
            with np.load(trace_path) as saved:
                trace = [(int(t), q, d, f) for q, (t, d, f)
                         in zip(saved["qpos"], saved["telemetry"])]
            video = render_video(env, renderer, options, videos, row, trace, remaining)
            if video:
                atomic_json(destination, {**row, "video": video})
                trace_path.unlink()
