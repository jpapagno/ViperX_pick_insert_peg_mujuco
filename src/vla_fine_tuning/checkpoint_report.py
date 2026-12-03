"""Rebuild persistent checkpoint reports from episode journals and the shared ledger."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from src.vla_fine_tuning.train import read_json

HOLES = ("left", "middle", "right")
FLAGS = ("success", "grasp_success", "alignment_success", "insertion_success")


def json_lines(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.endswith("\n") and line.strip()]


def atomic_text(path, content):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    if not rows:
        atomic_text(path, "")
        return
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)
    pending.replace(path)


def build_rows(out, training):
    ledger = read_json(training / "gpu_budget.json")
    history = json_lines(training / "gpu_budget_history.jsonl")
    episodes, groups = [], []
    for group in sorted((out / "runs").glob("*")):
        rows = [read_json(path) for path in sorted((group / "episodes").glob("*.json"))]
        if not rows:
            continue
        episodes.extend({k: v for k, v in row.items() if not k.endswith("_latencies_ms")}
                        for row in rows)
        info = read_json(group / "group.json")
        key = str(group.resolve())
        elapsed = sum(item["elapsed_gpu_seconds"] for item in history
                      if item["stage"] in ("evaluate", "pipeline_eval") and item.get("worker_directory") == key)
        active = ledger.get("active", {})
        if active.get("worker_directory") == key:
            elapsed += ledger.get("pipeline_evaluation_seconds", 0) - active["base"] if (
                active["stage"] == "pipeline_eval") else ledger["part3_seconds"] - active["base"]
        groups.append(summarize(info, rows, elapsed))
    return episodes, sorted(groups, key=lambda row: (row["training_step"], row["execution_horizon"]))


def summarize(info, rows, elapsed):
    summary = {**info, "episodes": len(rows), "evaluation_gpu_hours": elapsed / 3600}
    for hole in HOLES:
        attempted = [row for row in rows if row["target_hole"] == hole]
        add_rate(summary, f"{hole}_success", sum(row["success"] for row in attempted), len(attempted))
    for flag in FLAGS:
        add_rate(summary, flag, sum(row[flag] for row in rows), len(rows))
    for source, dest in (("max_insertion_depth_mm", "mean_insertion_depth_mm"),
                         ("peak_contact_force_N", "mean_peak_force_N"),
                         ("duration_s", "mean_duration_s")):
        summary[dest] = mean(row[source] for row in rows)
    summary["maximum_force_N"] = max(row["peak_contact_force_N"] for row in rows)
    summary["p90_peak_force_N"] = float(np.percentile([row["peak_contact_force_N"] for row in rows], 90))
    summary["force_violations"] = sum(row.get("force_limit_violation", row["peak_contact_force_N"] > 15)
                                      for row in rows)
    summary["failure_modes"] = {mode: sum(r["failure_mode"] == mode for r in rows)
                                for mode in sorted({r["failure_mode"] for r in rows if r["failure_mode"]})}
    for key in ("lateral_alignment_error_mm", "peg_orientation_error_deg"):
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[f"median_{key}"] = float(np.median(values)) if values else None
    for kind in ("chunk", "queue"):
        samples = [value for row in rows for value in row[f"{kind}_latencies_ms"]]
        summary[f"mean_{kind}_latency_ms"] = mean(samples) if samples else None
        summary[f"p95_{kind}_latency_ms"] = float(np.percentile(samples, 95)) if samples else None
    return summary


def add_rate(row, key, successes, total):
    row[f"{key}_count"] = successes
    row[f"{key}_total"] = total
    row[f"{key}_pct"] = 100 * successes / total if total else None


def markdown(groups):
    labels = ["Metric", *(f"{g['checkpoint']} · h={g['execution_horizon']}" for g in groups)]
    fields = [
        ("Optimizer steps", "training_step", ",d"),
        ("Training GPU-hours", "training_gpu_hours", ".4f"),
        ("Smoothed training loss", "smoothed_training_loss", ".5g"),
        ("Learning rate", "learning_rate", ".4g"),
        ("Equivalent dataset passes", "dataset_passes", ".3f"),
        ("Left-hole success", "left_success", "rate"), ("Middle-hole success", "middle_success", "rate"),
        ("Right-hole success", "right_success", "rate"), ("Overall success", "success", "rate"),
        ("Grasp success", "grasp_success", "rate"), ("Successful alignment", "alignment_success", "rate"),
        ("Insertion success", "insertion_success", "rate"),
        ("Mean maximum target insertion depth (mm)", "mean_insertion_depth_mm", ".2f"),
        ("Mean peak contact force (N)", "mean_peak_force_N", ".2f"),
        ("P90 peak contact force (N)", "p90_peak_force_N", ".2f"),
        ("Force-limit violations", "force_violations", ",d"),
        ("Median lateral error (mm)", "median_lateral_alignment_error_mm", ".2f"),
        ("Median peg tilt (deg)", "median_peg_orientation_error_deg", ".2f"),
        ("Maximum contact force (N)", "maximum_force_N", ".2f"),
        ("Mean episode duration (s)", "mean_duration_s", ".2f"),
        ("Mean chunk inference latency (ms)", "mean_chunk_latency_ms", ".2f"),
        ("P95 chunk inference latency (ms)", "p95_chunk_latency_ms", ".2f"),
        ("Mean queued action latency (ms)", "mean_queue_latency_ms", ".3f"),
        ("P95 queued action latency (ms)", "p95_queue_latency_ms", ".3f"),
        ("Evaluation GPU-hours", "evaluation_gpu_hours", ".4f"),
    ]

    def cell(row, key, spec):
        if spec == "rate":
            value = row[f"{key}_pct"]
            return ("—" if value is None else
                    f"{row[f'{key}_count']}/{row[f'{key}_total']} ({value:.0f}%)")
        value = row[key]
        return "—" if value is None else format(value, spec)

    table = [labels, ["---"] + ["---:"] * len(groups)]
    table += [[label, *(cell(g, key, spec) for g in groups)] for label, key, spec in fields]
    return "# SmolVLA checkpoint comparison\n\n" + "\n".join(
        "| " + " | ".join(row) + " |" for row in table) + "\n"


def plots(out, training, groups):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = out / "plots"
    destination.mkdir(exist_ok=True)
    metrics = [row for row in json_lines(training / "metrics.jsonl") if "smoothed_loss" in row]
    metrics = metrics[::max(1, len(metrics) // 3500)]
    step = [row["step"] for row in metrics]

    def draw(name, xlabel, ylabel, lines, *, log=False, rates=False):
        fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
        for label, xs, ys, marker in lines:
            ax.plot(xs, [np.nan if v is None else v for v in ys], label=label, marker=marker)
        if log:
            ax.set_yscale("log")
        if rates:
            ax.set_ylim(-2, 102)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        if len(lines) > 1:
            ax.legend(loc="best", fontsize=8)
        temp = destination / f".{name}.png"
        fig.savefig(temp, dpi=110)
        plt.close(fig)
        temp.replace(destination / f"{name}.png")

    loss = [(label, step, [row[key] for row in metrics], None)
            for label, key in (("Raw", "loss"), ("Smoothed", "smoothed_loss"))]
    draw("training_loss", "Optimizer step", "Training loss", loss)
    draw("training_loss_log", "Optimizer step", "Training loss", loss, log=True)
    for name, key, label in (("learning_rate", "learning_rate", "Learning rate"),
                             ("gpu_hours", "cumulative_gpu_hours", "Cumulative Part 3 GPU-hours")):
        draw(name, "Optimizer step", label, [(label, step, [row[key] for row in metrics], None)])

    def series(keys, time=True):
        lines = []
        for horizon in sorted({g["execution_horizon"] for g in groups}):
            rows = [g for g in groups if g["execution_horizon"] == horizon]
            xs = [g["training_gpu_hours"] if time else f"{g['checkpoint']}" for g in rows]
            lines.extend((f"{label} (h={horizon})", xs, [g[key] for g in rows], "o")
                         for label, key in keys)
        return lines

    specs = [
        ("success_vs_training_hours", "Success (%)", [("Overall", "success_pct")], True),
        ("success_by_hole", "Success (%)", [(h.title(), f"{h}_success_pct") for h in HOLES], True),
        ("success_by_stage", "Success (%)", [(k.title(), f"{k}_success_pct")
                                              for k in ("grasp", "alignment", "insertion")], True),
        ("insertion_depth", "Mean maximum target insertion depth (mm)",
         [("Depth", "mean_insertion_depth_mm")], False),
    ]
    for name, label, keys, rates in specs:
        draw(name, "Training GPU-hours", label, series(keys), rates=rates)
    draw("inference_latency", "Checkpoint", "Policy latency (ms)",
         series([("Chunk mean", "mean_chunk_latency_ms"), ("Chunk P95", "p95_chunk_latency_ms"),
                 ("Queue mean", "mean_queue_latency_ms"), ("Queue P95", "p95_queue_latency_ms")],
                time=False))


def regenerate(out, training):
    episodes, groups = build_rows(out, training)
    write_csv(out / "episode_results.csv", episodes)
    write_csv(out / "checkpoint_summary.csv", groups)
    atomic_text(out / "checkpoint_comparison.md", markdown(groups))
    plots(out, training, groups)
