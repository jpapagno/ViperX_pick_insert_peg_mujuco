"""Run and summarize matched, headless demonstrator ablations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from itertools import pairwise
import json
import os
from pathlib import Path
import signal

from filelock import FileLock, Timeout
import numpy as np

from src.demonstrator.demonstrator import TARGET_HOLES
from src.demonstrator.demonstrator_ablation import CONTROLLERS, MODIFICATIONS, REMOVALS, Diagnostics, execute_trial
from src.demonstrator.environment import Environment
from src.stress_testing.evaluate import EpisodeScore
from src.episode_generation.randomization import NOMINAL, TRAINING, compile_scene, sample_scene
from src.episode_generation.recording import atomic_json


PRESETS = {**CONTROLLERS, **REMOVALS}


def scene_plan(holes, episodes_per_hole, base_seed):
    # Training masks off the high bit. Stable slots preserve matches across subsets.
    start = int(np.random.SeedSequence([base_seed, 2819]).generate_state(1, dtype=np.uint64)[0])
    return [
        {"scene_kind": "nominal" if index == 0 else "randomized", "target_hole": hole,
         "scene_seed": (1 << 63) | ((start + index * len(TARGET_HOLES) + slot) % (1 << 63))}
        for slot, hole in enumerate(TARGET_HOLES)
        if hole in holes
        for index in range(episodes_per_hole + 1)
    ]


def run_episode(job):
    diagnostics = Diagnostics()
    scene = None
    env = None
    try:
        category = "physics" if job["scene_kind"] == "randomized" else "nominal"
        scene = sample_scene(job["scene_seed"], category)
        env = Environment(model=compile_scene(scene))
        score = EpisodeScore(env, job["target_hole"])
        env.on_step = score.update
        execute_trial(env, job["target_hole"], PRESETS[job["variant"]], scene=scene,
                      diagnostics=diagnostics)
        metrics = score.result()
    except Exception as error:
        metrics = {
            "hole_entered": None, "insertion_depth_mm": None, "insertion_time_s": None,
            "peak_contact_force_N": float(env.peak_contact_force_n) if env is not None else None,
            "duration_s": round(env.data.time, 8) if env is not None else None,
            "spiral_activated": env.spiral_activated if env is not None else False,
        }
        metrics.update(success=False, failure_mode="episode_error",
                       error=f"{type(error).__name__}: {error}")
    return {**job, "sampled_values": scene, **metrics, **asdict(diagnostics)}


def episode_key(row):
    return row["variant"], row["target_hole"], row["scene_kind"], row["scene_seed"]


def load_episodes(log, expected):
    """Recover a torn final append. Reject discrepancies elsewhere in the journal."""
    rows = {}
    log.seek(0)
    while line := log.readline():
        offset = log.tell() - len(line)
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if line.endswith(b"\n"):
                raise
            log.truncate(offset)
            break
        key = episode_key(row)
        if key not in expected or key in rows:
            raise ValueError(f"Unexpected or duplicate episode in journal: {key}")
        rows[key] = row
        if not line.endswith(b"\n"):
            log.write(b"\n")
            log.flush()
            os.fsync(log.fileno())
    log.seek(0, os.SEEK_END)
    return rows


def worker_init():
    # Let the parent checkpoint results when Ctrl+C is pressed.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def evaluate_pending(pending, workers, log, rows, total):
    def save(future):
        row = future.result()
        log.write(json.dumps(row, allow_nan=False).encode("utf-8") + b"\n")
        log.flush()
        os.fsync(log.fileno())
        rows[episode_key(row)] = row
        if len(rows) == total or len(rows) % max(1, total // 20) == 0:
            print(f"Saved {len(rows)}/{total} episodes", flush=True)

    if not pending:
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(pending)), initializer=worker_init) as pool:
        futures = {}
        try:
            for job in pending:
                futures[pool.submit(run_episode, job)] = episode_key(job)
            for future in as_completed(futures):
                save(future)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            # An interrupt can arrive between appending a row and updating the index.
            recovered = load_episodes(log, rows.keys() | set(futures.values()))
            rows.update(recovered)
            print("Interrupted. Saving results from dispatched episodes.", flush=True)
            for future in as_completed([f for f in futures if not f.cancelled()]):
                if futures[future] not in rows:
                    save(future)
            raise


def quantile(rows, metric, fraction=0.5):
    values = [row[metric] for row in rows if row[metric] is not None]
    return float(np.quantile(values, fraction)) if values else None


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(rows, variants):
    groups = defaultdict(list)
    for row in rows:
        for kind in (row["scene_kind"], "all"):
            groups[kind, row["variant"]].append(row)
    summaries = []
    transitions = []
    for kind in ("randomized", "nominal", "all"):
        for variant in variants:
            group = groups[kind, variant]
            activated = [row for row in group if row["spiral_activated"]]
            by_hole = {hole: [row for row in group if row["target_hole"] == hole]
                       for hole in TARGET_HOLES}
            summaries.append({
                "scene_kind": kind, "variant": variant, "modification": MODIFICATIONS[variant],
                "episodes": len(group),
                **{f"{hole}_success_rate": rate(sum(row["success"] for row in part), len(part))
                   for hole, part in by_hole.items()},
                "overall_success_rate": rate(sum(row["success"] for row in group), len(group)),
                "median_peak_force_N": quantile(group, "peak_contact_force_N"),
                "p90_peak_force_N": quantile(group, "peak_contact_force_N", 0.9),
                "max_peak_force_N": quantile(group, "peak_contact_force_N", 1),
                "median_duration_s": quantile(group, "duration_s"),
                "failure_modes": dict(sorted(Counter(row["failure_mode"] for row in group
                                                    if not row["success"]).items())),
                "spiral_activation_rate": rate(len(activated), len(group)),
                "spiral_recovery_rate": rate(sum(row["spiral_recovery_success"] for row in activated),
                                             len(activated)),
                "median_pre_insertion_xy_error_mm": quantile(group, "pre_insertion_xy_error_mm"),
                "median_pre_insertion_peg_tilt_deg": quantile(group, "pre_insertion_peg_tilt_deg"),
            })

        def outcomes(variant):
            return {episode_key(row)[1:]: row["success"] for row in groups[kind, variant]
                    if row["failure_mode"] != "episode_error"}

        for before, after in pairwise(CONTROLLERS):
            if before not in variants or after not in variants:
                continue
            old, new = outcomes(before), outcomes(after)
            matched = old.keys() & new.keys()
            transitions.append({
                "scene_kind": kind, "from": before, "to": after, "matched": len(matched),
                "failure_to_success": sum(not old[key] and new[key] for key in matched),
                "success_to_failure": sum(old[key] and not new[key] for key in matched),
            })
    return {"by_variant": summaries, "matched_transitions": transitions}


def write_summary(output, rows, variants):
    summary = aggregate(rows, variants)
    atomic_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary["by_variant"][0]))
        writer.writeheader()
        for row in summary["by_variant"]:
            writer.writerow({**row, "failure_modes": json.dumps(row["failure_modes"])})

    lines = ["# Demonstrator ablation study", "",
             "Success rates include episode errors as failures. Matched transitions use pairs "
             "with valid controller outcomes. Spiral recovery uses the controller’s 2 mm exit threshold.", ""]

    def table(headers, records):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in records)
        lines.append("")

    def number(value, fmt):
        return "—" if value is None else format(value, fmt)

    for kind, title in (("randomized", "Randomized physics"), ("nominal", "Nominal"), ("all", "Combined")):
        group = [row for row in summary["by_variant"] if row["scene_kind"] == kind]
        lines += [f"## {title}", ""]
        table(
            ["Variant", "Modification", "Left success", "Middle success", "Right success", "Overall success",
             "Median peak force (N)", "P90 peak force (N)", "Max peak force (N)", "Median duration (s)"],
            ([row["variant"], row["modification"],
              *(number(row[f"{hole}_success_rate"], ".1%") for hole in (*TARGET_HOLES, "overall")),
              *(number(row[key], ".3f") for key in ("median_peak_force_N", "p90_peak_force_N",
                                                   "max_peak_force_N", "median_duration_s"))]
             for row in group),
        )
        table(
            ["Variant", "Episodes", "Failure modes", "Spiral activation", "Spiral recovery if activated",
             "Median XY error (mm)", "Median peg tilt (deg)"],
            ([row["variant"], row["episodes"],
              ", ".join(f"{mode} ({count})" for mode, count in row["failure_modes"].items()) or "—",
              number(row["spiral_activation_rate"], ".1%"), number(row["spiral_recovery_rate"], ".1%"),
              number(row["median_pre_insertion_xy_error_mm"], ".3f"),
              number(row["median_pre_insertion_peg_tilt_deg"], ".3f")] for row in group),
        )
        matched = [row for row in summary["matched_transitions"] if row["scene_kind"] == kind]
        if matched:
            table(["From", "To", "Matched scenes", "Failure → success", "Success → failure"],
                  ([row[key] for key in ("from", "to", "matched", "failure_to_success", "success_to_failure")]
                   for row in matched))
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args, variants, holes):
    scenes = scene_plan(holes, args.episodes_per_hole, args.base_seed)
    jobs = [{"variant": variant, **scene} for scene in scenes for variant in variants]
    config = {
        "version": 1, "base_seed": args.base_seed, "episodes_per_hole": args.episodes_per_hole,
        "variants": {variant: asdict(PRESETS[variant]) for variant in variants},
        "holes": holes, "scenes": scenes, "physics_ranges": TRAINING["physics"],
        "nominal_parameters": NOMINAL, "rendering": False, "visual_randomization": False,
    }
    config_path = args.output / "config.json"
    journal = args.output / "episodes.jsonl"
    if config_path.exists():
        if not args.resume or config != json.loads(config_path.read_text(encoding="utf-8")):
            raise ValueError("Use --resume with the original study options, or choose another output directory")
    elif journal.exists():
        raise ValueError("Episode journal has no config.json. Choose another output directory")
    else:
        atomic_json(config_path, config)

    with journal.open("a+b") as log:
        rows = load_episodes(log, {episode_key(job) for job in jobs})
        pending = [job for job in jobs if episode_key(job) not in rows]
        print(f"Study has {len(jobs)} episodes. Resuming with {len(rows)} saved; {len(pending)} pending.")
        evaluate_pending(pending, args.workers, log, rows, len(jobs))
    write_summary(args.output, [rows[episode_key(job)] for job in jobs], variants)
    print(f"Results written to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-per-hole", type=int, default=20, help="Randomized episodes per hole")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--variants", nargs="+", choices=tuple(CONTROLLERS), default=list(CONTROLLERS))
    parser.add_argument("--holes", nargs="+", choices=TARGET_HOLES, default=list(TARGET_HOLES))
    parser.add_argument("--base-seed", "--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output/ablation"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--removal-ablations", action="store_true", help="Include V9 and its nine removals")
    args = parser.parse_args()
    if args.episodes_per_hole < 0 or args.workers < 1 or args.base_seed < 0:
        parser.error("Use nonnegative episode count and seed, and at least one worker")
    variants = [variant for variant in CONTROLLERS if variant in args.variants
                or (args.removal_ablations and variant == "V9")]
    if args.removal_ablations:
        variants.extend(REMOVALS)
    holes = [hole for hole in TARGET_HOLES if hole in args.holes]
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.output / ".ablation.lock", timeout=0):
            run(args, variants, holes)
    except Timeout:
        parser.exit(1, "Another ablation run is using this output directory.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Run interrupted. Use --resume with the same study options to continue.\n")


if __name__ == "__main__":
    main()
