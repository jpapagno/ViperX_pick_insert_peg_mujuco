"""Reproducible assignment evaluation, per-episode journals and reports."""
from collections import Counter
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from PIL import Image

from src.vla_fine_tuning.checkpoint_report import atomic_text, write_csv
from src.demonstrator.demonstrator import TARGET_HOLES, execute_trial
from src.demonstrator.environment import Environment
from src.stress_testing.evaluate import learned_trial, variation_list
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import compile_scene, sample_distractors, sample_variation
from src.vla_fine_tuning.train import atomic_json, read_json


def plan(path, count, *, matched_trials=False):
    result = []
    variations = variation_list(path)
    # Reserve pending slots after the runnable cohort for the balance rotation.
    balance_order = sorted(range(len(variations)), key=lambda i: bool(variations[i].get("pending")))
    offsets = {index: order for order, index in enumerate(balance_order)}
    for i, variation in enumerate(variations):
        start = variation.get("seed", 0)
        textures = variation.get("balanced_textures", {})
        distractors = variation.get("balanced_distractors")
        pending = variation.get("pending")
        scene_slot = variation.get("scene_slot", i)
        ranges = {k: v for k, v in variation.items()
                  if k not in ("balanced_textures", "balanced_distractors", "pending", "scene_slot")}
        rng = np.random.default_rng(start)
        orders = {surface: rng.permutation(size) for surface, size in textures.items()}
        counts = rng.permutation(distractors["counts"]) if distractors else None
        for j in range(count):
            seed = start + j
            spec = {**ranges}
            if spec.get("target_hole", "random") == "random":
                offset = 0 if matched_trials else offsets[i]
                spec["target_hole"] = TARGET_HOLES[(j + offset) % len(TARGET_HOLES)]
            scene, target = sample_variation(spec, seed, path.parent)
            for surface, order in orders.items():
                scene["textures"][surface] = f"{surface}_{order[j % len(order)]}"
            if distractors:
                scene["distractors"] = sample_distractors(
                    np.random.default_rng([seed, 612]), int(counts[j % len(counts)]),
                    distractors["x_mm"], distractors["abs_y_mm"],
                )
            result.append({"scene_id": f"{scene_slot:02d}-{j:04d}", "variation": variation["name"],
                           "seed": seed, "target_hole": target, "pending": pending,
                           "instruction": variation.get("task_string", TRAINING_INSTRUCTIONS[target][0]),
                           "sampled_values": scene})
            if matched_trials:
                result[-1]["inference_seed"] = variations[0].get("seed", 0) + j
    return result


def classify(score, row):
    if row["success"]:
        return None
    if score.env.force_limit_exceeded:
        return "force_limit_violation"
    if row["failure_mode"] == "wrong_hole" or (score.near_wrong_hole and not score.approached):
        return "wrong_hole_selection"
    if not score.lifted:
        return "failed_grasp"
    if score.dropped:
        return "dropped_peg"
    if not score.approached:
        return "transport_failure"
    if score.closest_xy_mm is None:
        return "timeout" if row["failure_mode"] == "timeout" else "insufficient_insertion_depth"
    if score.rim_contact and row["max_insertion_depth_mm"] < 2:
        return "rim_contact_or_jamming"
    clearance = score.env.scene["radial_clearance_mm"][score.target]
    if row["max_insertion_depth_mm"] < 2 and score.closest_xy_mm > clearance:
        return "lateral_misalignment"
    if row["max_insertion_depth_mm"] < 2 and score.closest_tilt_deg > 5:
        return "orientation_misalignment"
    if score.rim_contact:
        return "rim_contact_or_jamming"
    return "insufficient_insertion_depth"


def journal(output):
    return [read_json(path) for path in sorted((output / "episodes").glob("*.json"))]


def evaluate(plan_rows, output, policy, *, remaining=lambda: True, media=True, memory_check=lambda: None,
             after_episode=None, trajectories=False, failures_per_variation=False):
    import torch
    from src.stress_testing.approach_diagnostics import ApproachDiagnostics
    from src.vla_fine_tuning.checkpoint_rollout import RolloutScore, VIDEO_STRIDE

    episodes = output / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    frames = output / "frames"
    examples = output / "examples"
    frames.mkdir(exist_ok=True)
    examples.mkdir(exist_ok=True)
    def media_key(row):
        return ((row["variation"], row["diagnostic_failure_stage"]) if failures_per_variation
                else row["failure_mode"])

    seen_modes = {media_key(row) for row in journal(output) if row.get("trace")}
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    for spec in plan_rows:
        ident = spec["scene_id"]
        destination = episodes / f"{ident}.json"
        if destination.exists() or spec.get("pending"):
            continue
        if not remaining():
            break
        started = monotonic()
        env = None
        trace = []
        try:
            scene = spec["sampled_values"]
            env = Environment(model=compile_scene(scene))
            env.reset(scene)
            score = RolloutScore(env, spec["target_hole"])
            diagnostics = ApproachDiagnostics(score, trajectory=trajectories)

            def update():
                score.update()
                diagnostics.update()
                tick = round(env.data.time / env.control_dt)
                if media and (tick % VIDEO_STRIDE == 0 or env.force_limit_exceeded):
                    trace.append((tick, env.data.qpos.copy(), score.final_depth * 1000,
                                  env.interval_peak_contact_force_n))

            env.on_step = update
            torch.manual_seed(spec.get("inference_seed", spec["seed"]))
            with mujoco.Renderer(env.model, height=480, width=640) as renderer:
                if media:
                    for camera in ("front", "wrist"):
                        path = frames / f"{ident.split('-')[0]}-{camera}.png"
                        if not path.exists():
                            renderer.update_scene(env.data, camera=camera, scene_option=options)
                            Image.fromarray(renderer.render()).save(path)
                if policy is None:
                    ticks = len(execute_trial(env, spec["target_hole"], scene=scene))
                else:
                    ticks = learned_trial(env, policy, spec["instruction"], renderer, options,
                                          should_continue=remaining, stop_on_force=True)
            if ticks is None:
                break
            row = {**score.result(), "timesteps": ticks}
            row["official_failure_mode"] = row["failure_mode"]
            row.update(diagnostics.result(row))
            row["failure_mode"] = classify(score, row)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            row = {"success": False, "failure_mode": "execution_error",
                   "official_failure_mode": None, "diagnostic_failure_stage": "execution_error",
                   "error": f"{type(exc).__name__}: {exc}", "hole_entered": None,
                   "insertion_depth_mm": None, "insertion_time_s": None,
                   "peak_contact_force_N": None, "duration_s": None, "force_limit_violation": False}
        mode = row["failure_mode"]
        row = {**spec, **row, "episode_wall_seconds": monotonic() - started}
        # Save results before exporting any video. Replay uses compact simulator poses only.
        if mode and trace and media_key(row) not in seen_modes and mode != "execution_error":
            path = examples / f"{ident}.npz"
            temporary = path.with_suffix(".partial.npz")
            np.savez_compressed(temporary, qpos=np.stack([q for _, q, _, _ in trace]),
                                telemetry=np.array([(t, d, f) for t, _, d, f in trace]))
            temporary.replace(path)
            row["trace"] = path.name
            seen_modes.add(media_key(row))
        atomic_json(destination, row)
        if after_episode:
            after_episode(row)
        memory_check()
        print(f"{spec['variation']}: {ident} {mode or 'success'}", flush=True)
    return journal(output)


def export_examples(output, remaining):
    from src.vla_fine_tuning.checkpoint_rollout import render_video

    directory = output / "examples"
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    for row in journal(output):
        if not remaining():
            break
        if not row.get("trace") or (directory / f"{row['scene_id']}.mp4").exists():
            continue
        scene = row["sampled_values"]
        env = Environment(model=compile_scene(scene))
        env.reset(scene)
        with np.load(directory / row["trace"]) as data:
            trace = [(int(t), q, d, f) for q, (t, d, f) in zip(data["qpos"], data["telemetry"])]
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            render_video(env, renderer, options, directory, {**row, "checkpoint": row["variation"]},
                         trace, remaining)


def summarize(plan_rows, rows):
    def stats(group):
        result = {"episodes": len(group), "successes": sum(r["success"] for r in group),
                  "failure_modes": dict(Counter(r["failure_mode"] for r in group if not r["success"]))}
        for key in ("peak_contact_force_N", "insertion_depth_mm"):
            vals = [r[key] for r in group if r.get(key) is not None]
            result[key] = dict(zip(("median", "p90", "max"), np.quantile(vals, [.5, .9, 1]).tolist())) if vals else None
        return result

    summaries = {}
    for variation in dict.fromkeys(spec["variation"] for spec in plan_rows):
        wanted = [spec for spec in plan_rows if spec["variation"] == variation]
        group = [row for row in rows if row["variation"] == variation]
        summaries[variation] = {**stats(group), "planned": len(wanted),
                                "pending_reason": wanted[0].get("pending"),
                                "by_hole": {h: stats([r for r in group if r["target_hole"] == h])
                                            for h in TARGET_HOLES}}
    return summaries


def report(output, plan_rows, runs):
    output.mkdir(parents=True, exist_ok=True)
    summaries = {name: summarize(plan_rows, rows) for name, rows in runs.items()}
    by_id = [{r["scene_id"]: r for r in rows if r["failure_mode"] != "execution_error"}
             for rows in runs.values()]
    matched = {}
    if len(by_id) == 2:
        first, second = by_id
        for ident in first.keys() & second.keys():
            variation = first[ident]["variation"]
            counts = matched.setdefault(variation, {"matched": 0, "failure_to_success": 0, "success_to_failure": 0})
            counts["matched"] += 1
            counts["failure_to_success"] += int(not first[ident]["success"] and second[ident]["success"])
            counts["success_to_failure"] += int(first[ident]["success"] and not second[ident]["success"])
    atomic_json(output / "summary.json", {"policies": summaries, "matched": matched})
    atomic_json(output / "episodes.json", [{"policy": name, **r} for name, rows in runs.items() for r in rows])
    samples = [r["episode_wall_seconds"] for rows in runs.values() for r in rows
               if r["failure_mode"] != "execution_error"]
    timing = ""
    if samples:
        median = float(np.median(samples))
        runnable = sum(not spec.get("pending") for spec in plan_rows)
        timing = (f"Median episode wall time {median:.1f} s. Estimated {runnable}-episode rollout time "
                  f"{median * runnable / 3600:.2f} h per policy before setup and video export.\n\n")
    lines = ["# Robustness evaluation\n\n", timing,
             "| Policy | Variation | Left | Middle | Right | Overall | Planned | P50 force (N) | P90 force (N) | "
             "P50 depth (mm) | Failure counts or pending reason |\n",
             "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |\n"]

    def ratio(row):
        n = row["episodes"]
        return f"{row['successes']}/{n} ({row['successes']/n:.0%})" if n else "—"

    def number(values, key):
        return f"{values[key]:.2f}" if values else "—"

    for name, groups in summaries.items():
        for variation, row in groups.items():
            holes = " | ".join(ratio(row["by_hole"][hole]) for hole in TARGET_HOLES)
            force = row["peak_contact_force_N"]
            message = row["pending_reason"] or ", ".join(f"{k}: {v}" for k, v in row["failure_modes"].items())
            lines.append(f"| {name} | {variation} | {holes} | {ratio(row)} | {row['planned']} | "
                         f"{number(force, 'median')} | {number(force, 'p90')} | "
                         f"{number(row['insertion_depth_mm'], 'median')} | {message or '—'} |\n")
    if matched:
        lines.extend(["\n| Variation | Matched | Failure → success | Success → failure |\n",
                      "| --- | ---: | ---: | ---: |\n"])
        for variation in dict.fromkeys(spec["variation"] for spec in plan_rows):
            if variation in matched:
                row = matched[variation]
                lines.append(f"| {variation} | {row['matched']} | {row['failure_to_success']} | "
                             f"{row['success_to_failure']} |\n")
    atomic_text(output / "comparison.md", "".join(lines))
    write_csv(output / "summary.csv", [{"policy": name, "variation": condition, **row}
                                       for name, items in summaries.items() for condition, row in items.items()])
    if samples:
        plots(output, runs, summaries)


def plots(output, runs, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, label in (("peak_contact_force_N", "Peak contact force (N)"),
                          ("insertion_depth_mm", "Maximum insertion depth (mm)")):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for name, rows in runs.items():
            values = sorted(row[metric] for row in rows if row.get(metric) is not None)
            if values:
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=name)
        ax.set(xlabel=label, ylabel="Cumulative episode fraction", ylim=(0, 1.03))
        ax.legend()
        fig.savefig(output / f"{metric}.png", dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, groups in summaries.items():
        names = list(groups)
        rates = [100 * r["successes"] / r["episodes"] if r["episodes"] else np.nan for r in groups.values()]
        ax.plot(rates, names, "o", label=name)
    ax.set(xlim=(-2, 102), xlabel="Success (%)")
    ax.legend()
    fig.savefig(output / "success_per_variation.png", dpi=180)
    plt.close(fig)


def evaluate_cli(args):
    from filelock import FileLock, Timeout
    from src.paths import ROOT, SUBMISSION_CHECKPOINT

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = plan(args.variations.resolve(), args.episodes)
    with FileLock(output / ".evaluation.lock", timeout=0):
        base, residual, horizon = args.checkpoint, args.residual_checkpoint, args.execution_horizon
        if args.policy == "final" and base is None and residual is None:
            selection_path = ROOT / "output/pipeline/selected_final.json"
            if selection_path.is_file():
                selection = read_json(selection_path)
                base = ROOT / selection["vla"]
                residual = ROOT / selection["residual"] if selection["residual"] else None
                horizon = selection["execution_horizon"] if horizon is None else horizon
            elif SUBMISSION_CHECKPOINT.is_dir():
                base = SUBMISSION_CHECKPOINT
            else:
                raise SystemExit(
                    "No final policy has been selected. Supply --checkpoint and --residual-checkpoint "
                    "or run with --policy vla."
                )
        elif args.policy == "final" and residual is None:
            raise ValueError("Supply both checkpoint paths or use the selected final policy")
        if args.policy != "demonstrator" and base is None:
            from src.vla_fine_tuning.policy import default_checkpoint

            base = default_checkpoint()
        manifest = output / "manifest.json"
        contract = {"scenes": rows, "policy": args.policy, "horizon": horizon,
                    "checkpoint": str(base.resolve()) if base else None,
                    "residual": str(residual.resolve()) if residual else None}
        if manifest.exists() and (not args.resume or read_json(manifest) != contract):
            raise ValueError("Use --resume with the original options and checkpoint or a new output directory")
        from contextlib import ExitStack

        with ExitStack() as locks:
            memory_check = lambda: None
            if args.policy != "demonstrator" and args.device.startswith("cuda"):
                from src.insertion_learning.pipeline_worker import memory_guard

                try:
                    for lock in (".gpu-supervisor.lock", ".gpu-worker.lock"):
                        locks.enter_context(FileLock(ROOT / "output/part3" / lock, timeout=0))
                except Timeout as exc:
                    raise SystemExit(
                        "Another job is using the GPU. Retry when it finishes or use --device cpu."
                    ) from exc
                memory_check = locks.enter_context(memory_guard(7168, 7680))
            policy = None
            if args.policy != "demonstrator":
                from src.vla_fine_tuning.policy import Policy

                policy = Policy(base, device=args.device, execution_horizon=horizon,
                                residual_checkpoint=residual, final=False)
            atomic_json(manifest, contract)
            results = evaluate(rows, output, policy, memory_check=memory_check)
            report(output, rows, {args.policy: results})
            export_examples(output, lambda: True)
            errors = [row for row in results if row["failure_mode"] == "execution_error"]
            if errors:
                raise SystemExit(
                    f"{len(errors)} episode(s) could not run. First error: {errors[0]['error']}. "
                    f"See {output / 'episodes.json'}."
                )
