"""Live tables and final plots for the submission evaluation suites."""

from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.demonstrator.demonstrator import TARGET_HOLES
from src.vla_fine_tuning.train import atomic_json

RATES = {"Grasp": "grasp_retained", "Correct approach": "correct_hole_approach",
         "Approach ≤5 mm": "correct_approach_5mm", "Approach ≤2 mm": "correct_approach_2mm",
         "Wrong approach": "wrong_hole_approach", "Official success": "success",
         "Wrong-hole insertion": "wrong_hole_insertion"}
DIAGNOSTICS = """Grasp retention uses the existing lift latch (peg tip reaches 45 mm) and requires
no recorded drop. The existing drop latch uses a tip below 4 mm after lift and before 20 mm of entry
in any hole. Approach samples are taken at 50 Hz after lift with solver-active contact between the
peg and both fingers. Each hole uses its actual randomized center and opening height. XY thresholds
are inclusive (10, 5 and 2 mm), inside a ±20 mm vertical window. The closest qualifying hole wins
(ties in left, middle, right order) and wrong approach means any non-target hole qualifies. A recorded
drop excludes every approach in that episode. A missing target-window measurement is null.
Maximum target insertion depth and peak peg–fixture normal force use the existing scorer.
Official success and wrong-hole insertion retain the existing assignment rules.

Diagnostic failure precedence for an unsuccessful episode: execution error, force above 15 N,
official wrong-hole insertion, no lift, recorded drop, wrong-only approach, no correct approach,
correct approach but no 2 mm alignment, then failed insertion. The assignment and existing stress
failure fields are retained alongside this diagnostic stage.
"""


def valid(rows):
    return [row for row in rows if row["failure_mode"] != "execution_error"]


def markdown_table(groups, *, force=False, deltas=False):
    titles = ["Group", "Episodes", *RATES]
    if force:
        titles += ["Median peak force (N)", "P90 peak force (N)"]
    if deltas:
        titles += ["Δ grasp (pp)", "Δ correct approach (pp)", "Δ official success (pp)",
                   "Δ wrong-hole insertion (pp)"]
    lines = ["| " + " | ".join(titles) + " |", "| " + " | ".join("---" for _ in titles) + " |"]
    baseline = None
    for group, rows in groups.items():
        scored = valid(rows)
        n = len(scored)
        counts = [sum(r[key] for r in scored) for key in RATES.values()]
        rates = [f"{count}/{n} ({count/n:.1%})" if n else "—" for count in counts]
        values = [str(group), str(len(rows)), *rates]
        if force:
            forces = [r["peak_contact_force_N"] for r in scored]
            values += [f"{np.quantile(forces, q):.2f}" if forces else "—" for q in (.5, .90)]
        if deltas:
            comparable = [r for r in scored if (r["target_hole"], r["inference_seed"]) in baseline.keys()] if (
                baseline is not None) else []
            if baseline is None:
                baseline = {(r["target_hole"], r["inference_seed"]): r for r in scored}
                values += ["+0.0" if n else "—"] * 4
            else:
                keys = ("grasp_retained", "correct_hole_approach", "success", "wrong_hole_insertion")
                values += [f"{100 * np.mean([int(r[key]) - int(baseline[r['target_hole'], r['inference_seed']][key]) for r in comparable]):+.1f}"
                           if comparable else "—" for key in keys]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def confusion(rows):
    columns = (*TARGET_HOLES, None)
    matrix = np.zeros((3, 4), dtype=int)
    for row in valid(rows):
        matrix[TARGET_HOLES.index(row["target_hole"]), columns.index(row["approached_hole"])] += 1
    lines = ["| Instruction | Left | Middle | Right | None |", "| --- | ---: | ---: | ---: | ---: |"]
    lines.extend("| " + " | ".join(map(str, (hole, *values))) + " |"
                 for hole, values in zip(TARGET_HOLES, matrix))
    return matrix, "\n".join(lines)


def groups_for(suite, plans, rows):
    key = "target_hole" if suite == "instruction_conditioning" else "variation"
    groups = dict.fromkeys((spec[key] for spec in plans))
    return {label: [row for row in rows if row[key] == label] for label in groups}


def suite_report(output, suite, plans, rows):
    groups = groups_for(suite, plans, rows)
    n = len(rows)
    errors = n - len(valid(rows))
    table = markdown_table(groups, force=suite == "part6", deltas=suite == "part5")
    lines = [f"# {suite.replace('_', ' ').title()}", "",
             f"Scored {n - errors}/{len(plans)} episodes. Remaining {len(plans) - n + errors}. "
             f"Execution errors in the current journal {errors}.",
             "Rate denominators use scored episodes. Wording deltas pair each category with nominal by seed and target.",
             "", table]
    if suite == "instruction_conditioning":
        scenes = defaultdict(list)
        for row in valid(rows):
            scenes[row["inference_seed"]].append(row)
        complete = [g for g in scenes.values() if len(g) == 3]
        correct = sum(all(r["approached_hole"] == r["target_hole"] for r in g) for g in complete)
        lines += ["", f"All three instructed holes correctly approached in {correct}/{len(complete)} complete triplets.",
                  "", confusion(rows)[1]]
    if suite == "part5":
        for category, selected in groups.items():
            lines += ["", f"## {category}", "", confusion(selected)[1]]
        strings = {spec["instruction"]: [row for row in rows if row["instruction"] == spec["instruction"]]
                   for spec in plans}
        atomic_text(output / "per_instruction_results.md",
                    "# Exact instructions\n\n" + markdown_table(strings) + "\n")
    if suite == "part6":
        lines += ["", "The actuator comparison uses the repository's original and locally tuned simulator "
                  "controllers. Real-arm Part 7 calibration evidence is unavailable.", "", DIAGNOSTICS]
        examples = [r for r in rows if r.get("trace")]
        lines += ["", "## Representative failures", ""]
        lines += [f"- {r['variation']} · {r['diagnostic_failure_stage']} · [{r['scene_id']} trace](examples/{r['trace']})"
                  for r in examples]
    atomic_text(output / "summary.md", "\n".join(lines) + "\n")
    atomic_json(output / "episodes.json", rows)
    return table


def save_figure(fig, filename):
    pending = filename.with_suffix(".tmp.png")
    fig.tight_layout()
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(filename)


def bars(output, groups, keys):
    fig, ax = plt.subplots(figsize=(max(8, len(groups) * .9), 4.8))
    slots = np.arange(len(groups))
    width = .72 / len(keys)
    for i, key in enumerate(keys):
        rates = [100 * np.mean([r[RATES[key]] for r in valid(g)]) if valid(g) else np.nan
                 for g in groups.values()]
        ax.bar(slots + width * (i - (len(keys) - 1) / 2), rates, width, label=key)
    ax.set(ylim=(0, 103), ylabel="Scored episodes (%)")
    ax.set_xticks(slots, groups, rotation=30, ha="right")
    ax.legend()
    save_figure(fig, output)


def plot_confusion(matrix, filename, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > .55 * matrix.max() else "black")
    ax.set_xticks(range(4), (*TARGET_HOLES, "none"))
    ax.set_yticks(range(3), TARGET_HOLES)
    ax.set(xlabel="Approached hole", ylabel="Instructed hole", title=title)
    save_figure(fig, filename)


def trajectory(ax, row, *, color):
    xy = np.asarray(row.get("held_peg_trajectory_mm"))
    if xy.size:
        ax.plot(xy[:, 1], xy[:, 2], color=color, label=row["target_hole"], lw=1.2)
        ax.scatter(xy[-1, 1], xy[-1, 2], color=color, s=16)
    for hole, (x, y, _z) in zip(TARGET_HOLES, row["hole_centers_mm"]):
        ax.scatter(x, y, facecolors="none", edgecolors="black", s=55)
        ax.annotate(hole, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7)
    ax.set(xlabel="World X (mm)", ylabel="World Y (mm)", aspect="equal")


def plots(output, suite, plans, rows):
    groups = groups_for(suite, plans, rows)
    if not valid(rows):
        return
    if suite == "part6":
        bars(output / "robustness.png", groups, ("Grasp", "Correct approach"))
        bars(output / "alignment_thresholds.png", groups,
             ("Correct approach", "Approach ≤5 mm", "Approach ≤2 mm"))
        fig, ax = plt.subplots(figsize=(11, 5))
        names, forces = zip(*[(name, [r["peak_contact_force_N"] for r in valid(group)])
                              for name, group in groups.items() if valid(group)])
        ax.boxplot(forces, tick_labels=names)
        ax.axhline(15, color="firebrick", ls="--", label="15 N hard limit")
        ax.set(ylabel="Peak peg–fixture force (N)")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend()
        save_figure(fig, output / "peak_force_distributions.png")
        fig, ax = plt.subplots(figsize=(12, 5))
        failures = [Counter(r["diagnostic_failure_stage"] or "success" for r in g) for g in groups.values()]
        bottom = np.zeros(len(groups))
        for kind in sorted(set().union(*failures)):
            values = np.asarray([counts[kind] for counts in failures])
            ax.bar(list(groups), values, bottom=bottom, label=kind.replace("_", " "))
            bottom += values
        ax.set(ylabel="Episodes")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(fontsize=8)
        save_figure(fig, output / "failure_modes.png")
    elif suite == "part5":
        bars(output / "language_generalization.png", groups, ("Grasp", "Correct approach"))
        for name, g in groups.items():
            plot_confusion(confusion(g)[0], output / f"confusion_{name}.png", name)
    else:
        plot_confusion(confusion(rows)[0], output / "confusion_matrix.png", "Matched instructions")
        folder = output / "trajectories"
        folder.mkdir(exist_ok=True)
        scenes = defaultdict(list)
        for row in valid(rows):
            scenes[row["inference_seed"]].append(row)
        representative = max(scenes.values(), key=lambda g: (len(g), sum(r["correct_hole_approach"] for r in g)))
        colors = dict(zip(TARGET_HOLES, ("#176ba0", "#b75216", "#267447")))
        for seed, group in scenes.items():
            fig, ax = plt.subplots(figsize=(8, 5))
            for row in group:
                trajectory(ax, row, color=colors[row["target_hole"]])
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            ax.set_title(f"Matched scene {seed}")
            save_figure(fig, folder / f"{seed}.png")
        fig, axes = plt.subplots(1, len(representative), figsize=(6 * len(representative), 5), squeeze=False)
        for ax, row in zip(axes[0], representative):
            trajectory(ax, row, color=colors[row["target_hole"]])
            ax.set_title(row["instruction"])
        save_figure(fig, output / "representative_triplet.png")
