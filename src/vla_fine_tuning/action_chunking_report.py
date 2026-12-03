"""Build action chunking reports from the shared checkpoint journals."""
import csv
from statistics import mean, median

import numpy as np

from src.vla_fine_tuning.checkpoint_report import add_rate, atomic_text, json_lines, summarize, write_csv
from src.vla_fine_tuning.train import atomic_json, read_json

HORIZONS = (10, 5, 1)
FIELDS = [
    ("Evaluation status", "status", ""),
    ("Episodes completed", "episodes", "d"),
    ("Left-hole success", "left_success", "rate"),
    ("Middle-hole success", "middle_success", "rate"),
    ("Right-hole success", "right_success", "rate"),
    ("Overall success", "success", "rate"),
    ("Grasp success", "grasp_success", "rate"),
    ("Grasp retention", "grasp_retention", "rate"),
    ("Correct-hole selection", "correct_hole", "rate"),
    ("Successful alignment", "alignment_success", "rate"),
    ("Insertion success", "insertion_success", "rate"),
    ("Mean maximum insertion depth (mm)", "mean_insertion_depth_mm", ".2f"),
    ("Median lateral error (mm)", "median_lateral_alignment_error_mm", ".2f"),
    ("Median peg tilt (deg)", "median_peg_orientation_error_deg", ".2f"),
    ("Median minimum insertion-stage lateral error (mm)", "median_min_insertion_lateral_error_mm", ".2f"),
    ("Median approach peg tilt (deg)", "median_approach_tilt_deg", ".2f"),
    ("Mean peak contact force (N)", "mean_peak_force_N", ".2f"),
    ("P90 peak contact force (N)", "p90_peak_force_N", ".2f"),
    ("Maximum contact force (N)", "maximum_force_N", ".2f"),
    ("Force-limit violations", "force_violations", "d"),
    ("Mean episode duration (s)", "mean_duration_s", ".2f"),
    ("Mean chunk inference latency (ms)", "mean_chunk_latency_ms", ".2f"),
    ("P95 chunk inference latency (ms)", "p95_chunk_latency_ms", ".2f"),
    ("Mean queued action latency (ms)", "mean_queue_latency_ms", ".3f"),
    ("P95 queued action latency (ms)", "p95_queue_latency_ms", ".3f"),
    ("Mean chunks generated per episode", "mean_chunks", ".1f"),
    ("Evaluation GPU-hours", "evaluation_gpu_hours", ".4f"),
    ("Wall-clock evaluation duration (s)", "evaluation_wall_seconds", ".1f"),
    ("Real-time factor (rollout)", "real_time_factor", ".3f"),
    ("Control intervals within 20 ms", "control_on_time", "rate"),
    ("Sustains synchronous 50 Hz", "sustains_50hz", ""),
]
NOTES = """Correct-hole selection requires the named hole to have the deepest recorded entry
(at least 2 mm). Grasp retention is the fraction of
lifted episodes without a recorded drop. Approach tilt is sampled on first entering
the existing near-target scoring window after lift, and insertion-stage lateral
error is the minimum within that window at or below the opening plane. Both
medians exclude episodes without an eligible sample.

The real-time factor divides simulated duration by summed episode rollout wall time.
The 50 Hz check counts full synchronous control intervals, including camera rendering,
policy service, and physics. Every interval must fit within 20 ms. Chunk and queued
latency measure only policy service. Evaluation wall time includes the entire worker
lease, from initialization through teardown, summed across resumes and excluding gaps.
An em dash indicates unavailable data or an empty denominator.
"""


def group_path(root, horizon):
    name = "00109477-h10-hourly" if horizon == 10 else f"00109477-h{horizon}-action-chunking"
    return root.parent / "runs" / name


def journal(directory):
    return [read_json(path) for path in sorted((directory / "episodes").glob("*.json"))]


def lease_times(root, training):
    data = read_json(training / "gpu_budget.json")
    history = json_lines(training / "gpu_budget_history.jsonl")
    elapsed = {}
    for horizon in HORIZONS:
        path = group_path(root, horizon)
        # The completed baseline journals were moved from the hourly evaluation directory.
        locations = {str(path), str(path.parents[2] / "evaluation_1_hour_in" / "runs" / path.name)}
        times = [row["elapsed_gpu_seconds"] for row in history
                 if row["stage"] in ("evaluate", "pipeline_eval")
                 and row.get("worker_directory") in locations]
        active = data.get("active", {})
        if active.get("worker_directory") == str(path):
            times.append(max(0, data["part3_seconds"] - active["base"]))
        elapsed[horizon] = sum(times) if times else None
    return elapsed


def aggregate(info, rows, elapsed=None, expected=15):
    result = (summarize(info, rows, elapsed or 0) if rows else {**info, "episodes": 0})
    result.update(status="Complete" if len(rows) == expected else "Incomplete",
                  requested_episodes=expected,
                  evaluation_gpu_hours=elapsed / 3600 if elapsed is not None else None,
                  evaluation_wall_seconds=elapsed)
    if not rows:
        return result
    lifted = [row for row in rows if row["grasp_success"]]
    add_rate(result, "grasp_retention", sum(not row["peg_drop"] for row in lifted), len(lifted))
    add_rate(result, "correct_hole", sum(row["hole_entered"] == row["target_hole"] for row in rows), len(rows))
    result["mean_chunks"] = mean(len(row["chunk_latencies_ms"]) for row in rows)
    wall = sum(row["episode_wall_seconds"] for row in rows)
    result["real_time_factor"] = sum(row["duration_s"] for row in rows) / wall if wall else None
    for key in ("min_insertion_lateral_error_mm", "approach_tilt_deg"):
        samples = [row[key] for row in rows if row.get(key) is not None]
        result[f"median_{key}"] = median(samples) if samples else None
    if all("control_intervals" in row for row in rows):
        ticks = sum(row["control_intervals"] for row in rows)
        misses = sum(row["control_deadline_misses"] for row in rows)
        add_rate(result, "control_on_time", ticks - misses, ticks)
        result["sustains_50hz"] = "Yes" if misses == 0 else "No"
    elif any(ms > 20 for row in rows for ms in row["chunk_latencies_ms"]):
        # Policy-only timing supplies a lower bound on the full synchronous interval.
        result["sustains_50hz"] = "No"
    return result


def table(summaries):
    def cell(row, key, fmt):
        if fmt == "rate":
            pct = row.get(f"{key}_pct")
            if pct is not None:
                return f"{row[f'{key}_count']}/{row[f'{key}_total']} ({pct:.1f}%)"
        elif row.get(key) is not None:
            return format(row[key], fmt)
        return "—"

    columns = [f"h={row['execution_horizon']}" for row in summaries]
    lines = [["Metric", *columns], ["---", *(["---:"] * len(columns))]]
    lines.extend([label, *(cell(row, key, fmt) for row in summaries)] for label, key, fmt in FIELDS)
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def shared_csv(path, rows, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        previous = list(csv.DictReader(stream))
    def key(row):
        return tuple(str(row.get(k, "")) for k in keys)
    replacing = {key(row) for row in rows}
    write_csv(path, [row for row in previous if key(row) not in replacing] + rows)


def publish(root, training):
    elapsed = lease_times(root, training)
    by_horizon = {h: journal(group_path(root, h)) for h in HORIZONS}
    info = {h: read_json(group_path(root, h) / "group.json") for h in HORIZONS}
    summary = [aggregate(info[h], by_horizon[h], elapsed[h]) for h in HORIZONS]
    matched = []
    report = "# SmolVLA 00109477 action chunking\n\n" + table(summary) + "\n" + NOTES
    for i, a in enumerate(HORIZONS):
        for b in HORIZONS[i + 1:]:
            if all(len(by_horizon[h]) == 15 for h in (a, b)):
                continue
            ids = {row["scene_id"] for row in by_horizon[a]} & {row["scene_id"] for row in by_horizon[b]}
            pair = [aggregate(info[h], [row for row in by_horizon[h] if row["scene_id"] in ids])
                    for h in (a, b)]
            report += f"\n## Matched scenes for h={a} and h={b}\n\n"
            report += f"Shared episodes ({len(ids)})"
            report += f" — {', '.join(sorted(ids))}.\n\n" + table(pair) if ids else ".\n"
            matched.extend({**row, "pair": f"h{a}-h{b}", "scene_ids": sorted(ids)} for row in pair)

    episodes = [{k: v for k, v in row.items() if not k.endswith("_latencies_ms")}
                for h in HORIZONS for row in by_horizon[h]]
    write_csv(root / "episode_results.csv", episodes)
    write_csv(root / "action_chunking_summary.csv", summary)
    write_csv(root / "matched_seed_summary.csv", matched)
    atomic_text(root / "action_chunking_comparison.md", report)

    keys = ("checkpoint", "execution_horizon")
    shared_csv(root.parent / "checkpoint_summary.csv", summary[1:], keys)
    shared_csv(root.parent / "episode_results.csv",
               [row for row in episodes if row["execution_horizon"] != 10], (*keys, "scene_id"))
    path = root.parent / "checkpoint_comparison.md"
    marker = "\n## Checkpoint 00109477 action chunking\n"
    original = path.read_text(encoding="utf-8").split(marker, 1)[0]
    atomic_text(path, original + marker + "\n" + table(summary[1:]))
    budget = read_json(training / "gpu_budget.json")
    atomic_json(root / "gpu_budget.json", {**budget, "action_chunking_seconds": sum(
        elapsed[h] or 0 for h in (5, 1)), "shared_ledger": str(training / "gpu_budget.json")})
    plots(root, summary)

    return {str(h): len(by_horizon[h]) for h in HORIZONS}


def plots(root, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = root / "plots"
    destination.mkdir(exist_ok=True)

    def save(fig, path):
        pending = path.with_suffix(".partial.png")
        fig.savefig(pending, dpi=110)
        plt.close(fig)
        pending.replace(path)

    specs = [
        ("Success (%)", [("Grasp", "grasp_success_pct"), ("Alignment", "alignment_success_pct"),
                         ("Insertion", "insertion_success_pct")]),
        ("Mean maximum depth (mm)", [("Depth", "mean_insertion_depth_mm")]),
        ("Lateral error (mm)", [("Median closest", "median_lateral_alignment_error_mm"),
                               ("Median insertion minimum", "median_min_insertion_lateral_error_mm")]),
        ("Peg tilt (deg)", [("At closest approach", "median_peg_orientation_error_deg"),
                           ("First approach", "median_approach_tilt_deg")]),
        ("Peak contact force (N)", [("Mean", "mean_peak_force_N"), ("P90", "p90_peak_force_N"),
                                    ("Maximum", "maximum_force_N")]),
        ("Policy service (ms)", [("Chunk mean", "mean_chunk_latency_ms"), ("Chunk P95", "p95_chunk_latency_ms"),
                                 ("Queue mean", "mean_queue_latency_ms"), ("Queue P95", "p95_queue_latency_ms")]),
        ("Evaluation GPU-hours", [("Charged", "evaluation_gpu_hours")]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for index, (ax, (ylabel, lines)) in enumerate(zip(axes.flat, specs)):
        for label, key in lines:
            ax.plot(range(len(summary)), [g[key] if g.get(key) is not None else np.nan for g in summary],
                    marker="o", label=label)
        if index == 5:
            ax.axhline(20, linestyle="--", color="black", label="20 ms control interval")
            ax.plot(range(len(summary)), [20 * h for h in HORIZONS], ":", color="gray",
                    label="Nominal intervals between replans")
        if len(lines) > 1:
            ax.legend(fontsize=7)
        ax.set(xticks=range(len(summary)), xticklabels=[f"h={h} ({g['episodes']}/15)"
               for h, g in zip(HORIZONS, summary)], ylabel=ylabel)
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(specs):]:
        ax.set_visible(False)
    save(fig, destination / "action_chunking.png")

    for h in (5, 1):
        for path in (root / "videos" / f"h{h}").glob("*.npz"):
            if ".partial." in path.name or not (group_path(root, h) / "episodes" / f"{path.stem}.json").exists():
                continue
            target = destination / f"h{h}-{path.stem}.png"
            if target.exists():
                continue
            with np.load(path) as trace:
                tick, depth, force, lateral, tilt = trace["telemetry"].T
            fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True, layout="constrained")
            fig.suptitle(f"00109477 | h={h} | {path.stem}")
            for ax, values, label in zip(axes, (lateral, tilt, depth, force),
                                        ("Lateral (mm)", "Tilt (deg)", "Depth (mm)", "Force (N)")):
                ax.plot(tick / 50, values)
                ax.set_ylabel(label)
                ax.grid(alpha=.2)
            axes[-1].set_xlabel("Simulated seconds")
            save(fig, target)
