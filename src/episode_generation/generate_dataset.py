"""Generate balanced ViperX demonstration quotas and append LeRobot milestones."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from filelock import FileLock

from src.episode_generation.dataset_export import dataset_paths, export_dataset, exported_ids
from src.demonstrator.demonstrator import TARGET_HOLES
from src.episode_generation.episode_video import FPS, render_episode
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import CATEGORIES
from src.episode_generation.recording import atomic_json, simulate

WEIGHTS = dict(zip(CATEGORIES, (1, 2, 2, 5)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quotas(episodes, categories):
    if episodes < 3 or episodes % 3:
        raise ValueError("An episode target must be a positive multiple of three")
    count = episodes // 3
    # Sequential highest averages keeps quotas monotonic across incremental targets.
    slots = Counter()
    for _ in range(count):
        choice = max(categories, key=lambda c: WEIGHTS[c] / (slots[c] + 1))
        slots[choice] += 1
    return {(cat, hole): slots[cat] for cat in categories for hole in TARGET_HOLES}


def instruction(seed, cat, hole, index):
    block, within = divmod(index, 10)
    rng = np.random.default_rng([seed, 319, CATEGORIES.index(cat), block])
    variants = rng.permutation([0] * 7 + [1, 2, 1 + block % 2])
    return TRAINING_INSTRUCTIONS[hole][variants[within]]


def run_job(output, job):
    path = output / "attempts" / f"{job['episode_id']}.json"
    result = read(path) if path.exists() else simulate(output, **job)
    if result["success"]:
        render_episode(output, result)
    return result


def group(attempt):
    return attempt["randomization_category"], attempt["target_hole"]


def distribution(values):
    if not values:
        return None
    data = np.asarray(values)
    return dict(zip(("min", "p50", "p90", "max"),
                    np.quantile(data, [0, .5, .9, 1], axis=0).tolist()))


def numeric_parameters(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from numeric_parameters(child, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from numeric_parameters(child, f"{prefix}[{i}]")
    elif isinstance(value, (float, int)):
        yield prefix, value


def summarize(output, attempts, ids, wall, initial_size=0):
    included = set(ids)
    rows = [{**a, "included_in_training": a["episode_id"] in included} for a in attempts]
    atomic_json(output / "episodes.json", rows)
    for row in rows:
        path = output / "attempts" / f"{row['episode_id']}.json"
        if read(path).get("included_in_training") != row["included_in_training"]:
            atomic_json(path, row)

    def metrics(selected):
        accepted = sum(a["included_in_training"] for a in selected)
        success = sum(a["success"] for a in selected)
        return {"attempted": len(selected), "successful_before_filtering": success,
                "accepted": accepted, "success_rate": success / len(selected) if selected else None,
                "failure_modes": dict(Counter(a["failure_mode"] for a in selected if not a["success"])),
                "peak_force_N": distribution([a["peak_contact_force_N"] for a in selected])}

    accepted_frames = sum(a["timesteps"] for a in rows if a["included_in_training"])
    report = {**metrics(rows), "wall_s_this_run": wall,
              "accepted_frames_per_camera": accepted_frames,
              "simulated_seconds_accepted": accepted_frames / FPS,
              "accepted_episodes_per_wall_minute": (len(ids) - initial_size) * 60 / wall if wall else None,
              "dataset_bytes": sum(p.stat().st_size for p in (output / "dataset").rglob("*") if p.is_file()),
              "by_hole": {h: metrics([a for a in rows if a["target_hole"] == h]) for h in TARGET_HOLES},
              "by_category": {c: metrics([a for a in rows if a["randomization_category"] == c])
                              for c in CATEGORIES},
              "by_category_and_hole": {f"{c}/{h}": metrics([a for a in rows if group(a) == (c, h)])
                                       for c in CATEGORIES for h in TARGET_HOLES},
              "instructions": dict(Counter(a["instruction"] for a in rows if a["included_in_training"]))}
    for c, metrics_by_category in report["by_category"].items():
        for name, subset in (("attempted", [a for a in rows if a["randomization_category"] == c]),
                             ("accepted", [a for a in rows if a["randomization_category"] == c
                                           and a["included_in_training"]])):
            samples = {}
            for a in subset:
                for key, value in numeric_parameters(a["sampled_values"]):
                    samples.setdefault(key, []).append(value)
            metrics_by_category[f"{name}_sampled_numeric_parameters"] = {
                k: distribution(v) for k, v in samples.items()}
            metrics_by_category[f"{name}_distractor_counts"] = dict(Counter(
                len(a["sampled_values"]["distractors"]) for a in subset))
            metrics_by_category[f"{name}_textures"] = {
                surface: dict(Counter(a["sampled_values"]["textures"][surface] for a in subset))
                for surface in ("table", "fixture", "peg")}
    atomic_json(output / "summary.json", report)


def generate(args):
    categories = (args.category,) if args.category else CATEGORIES
    stages = sorted(set([*args.milestones, args.episodes]))
    if stages[-1] != args.episodes:
        raise ValueError("Milestones must not exceed --episodes")
    stage_quotas = {stage: quotas(stage, categories) for stage in stages}
    requested = stage_quotas[args.episodes]
    output = args.output.resolve()
    start = perf_counter()
    for sub in ("attempts", "traces"):
        (output / sub).mkdir(parents=True, exist_ok=True)
    config = output / "run.json"
    if config.exists():
        if not args.resume or read(config)["seed"] != args.seed:
            raise ValueError("Use --resume with the original seed for an existing output")
    else:
        atomic_json(config, {"seed": args.seed})
    journal = output / "jobs.json"
    jobs = read(journal) if journal.exists() else []
    attempts = {}
    for p in sorted((output / "attempts").glob("*.json")):
        a = read(p)
        attempts[a["episode_id"]] = a
    current, _, _ = dataset_paths(output)
    ids = exported_ids(current)
    initial_size = len(ids)
    scene_indices = Counter()
    for c in CATEGORIES:
        scene_indices[c] = len({j["seed"] for j in jobs if j["category"] == c})
    existing = Counter(group(attempts[i]) for i in ids)
    if any(count > requested.get(key, 0) for key, count in existing.items()):
        raise ValueError("The requested quotas cannot contain the episodes already published here")
    with ProcessPoolExecutor(args.workers) as pool:
        for stage, desired in stage_quotas.items():
            accepted = [attempts[i] for i in ids]
            counts = Counter(group(a) for a in accepted)
            if all(counts[key] >= n for key, n in desired.items()):
                continue
            while True:
                candidates = []
                counts = Counter(group(a) for a in accepted)
                for key, a in sorted(attempts.items()):
                    if key not in ids and a["success"] and counts[group(a)] < desired.get(group(a), 0):
                        candidates.append(a)
                        counts[group(a)] += 1
                remaining = {key: n - counts[key] for key, n in desired.items()}
                if max(remaining.values()) <= 0:
                    break
                batch = [j for j in jobs if j["episode_id"] not in attempts]
                reserved = Counter((j["category"], j["target"]) for j in batch)
                for c in categories:
                    while len(batch) < args.workers * 2 and len(jobs) < args.max_attempts:
                        targets = [h for h in TARGET_HOLES if remaining[c, h] > reserved[c, h]]
                        if not targets:
                            break
                        raw = np.random.SeedSequence([args.seed, 719, CATEGORIES.index(c), scene_indices[c]])
                        seed = int(raw.generate_state(1, dtype=np.uint64)[0]) % (1 << 63)
                        scene_indices[c] += 1
                        for h in targets:
                            if len(jobs) == args.max_attempts:
                                break
                            job = dict(episode_id=f"{len(jobs):06d}", seed=seed, category=c, target=h,
                                       instruction=instruction(args.seed, c, h, counts[c, h] + reserved[c, h]))
                            jobs.append(job)
                            batch.append(job)
                            reserved[c, h] += 1
                if not batch:
                    break
                atomic_json(journal, jobs)
                futures = [pool.submit(run_job, output, job) for job in batch]
                for f in futures:
                    a = f.result()
                    attempts[a["episode_id"]] = a
                successful = sum(a["success"] for a in attempts.values())
                print(f"{len(attempts)} attempts, {successful} successful, {len(ids)} published", flush=True)
                summarize(output, list(attempts.values()), ids, perf_counter() - start, initial_size)
            if candidates:
                rerender = [pool.submit(render_episode, output, a) for a in candidates
                            if not (output / "rendered" / a["episode_id"] / "complete.json").exists()]
                for future in rerender:
                    future.result()
                export_dataset(output, candidates)
                ids = exported_ids(current)
                for a in candidates:
                    shutil.rmtree(output / "rendered" / a["episode_id"])
                print(f"Published {len(ids)} validated episodes", flush=True)
                summarize(output, list(attempts.values()), ids, perf_counter() - start, initial_size)
            if max(remaining.values()) > 0:
                print(f"Attempt limit reached. Quotas still open: {remaining}", flush=True)
                break
        representative = {}
        for a in attempts.values():
            if not a["success"]:
                representative.setdefault(a["failure_mode"], a)
        for future in [pool.submit(render_episode, output, a, failure=True)
                       for a in representative.values()]:
            future.result()
    summarize(output, list(attempts.values()), ids, perf_counter() - start, initial_size)
    return int(any(sum(group(attempts[i]) == key for i in ids) < n
                   for key, n in quotas(args.episodes, categories).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300, help="Total episodes, a positive multiple of three")
    parser.add_argument("--milestones", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--max-attempts", type=int, default=600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.max_attempts < 1 or args.seed < 0:
        parser.error("Use positive workers and attempts and a nonnegative seed")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    args.output.mkdir(parents=True, exist_ok=True)
    # A second writer must never replace a dataset or journal during publication.
    with FileLock(args.output / ".generation.lock", timeout=0):
        status = generate(args)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
