"""Summarize matched Part 5 results from an evaluator output directory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


TIERS = ("in-domain", "out-of-domain", "really-out-of-domain")
HOLES = ("left", "middle", "right")


def matched_results(plan, results):
    planned = defaultdict(dict)
    for spec in plan:
        tier, form, hole = spec["variation"].rsplit("-", 2)
        if tier not in TIERS or form not in ("1", "2", "3") or spec["target_hole"] != hole:
            raise ValueError(f"Invalid Part 5 variation {spec['variation']!r}")
        group = planned[hole, spec["seed"]]
        if (tier, form) in group:
            raise ValueError(f"Duplicate Part 5 trial for {hole}, seed {spec['seed']}, {tier}, form {form}")
        group[tier, form] = spec

    matched = defaultdict(list)
    for (hole, seed), group in planned.items():
        specs = list(group.values())
        if len(specs) != 9 or any(s["sampled_values"] != specs[0]["sampled_values"] for s in specs):
            raise ValueError(f"Part 5 requires nine prompts on the same scene for {hole}, seed {seed}")
        rows = {key: results.get(spec["scene_id"]) for key, spec in group.items()}
        if any(row is None or row["failure_mode"] == "execution_error" for row in rows.values()):
            continue
        for (tier, _), row in rows.items():
            matched[tier, hole].append(row)
    return len(planned), matched


def comparison(plan, results):
    planned, matched = matched_results(plan, results)
    completed = sum(len(matched[TIERS[0], hole]) for hole in HOLES) // 3
    errors = sum(row["failure_mode"] == "execution_error" for row in results.values())
    lines = [
        "# Part 5 · Language generalization",
        "",
        f"Complete matched scene and target groups: {completed}/{planned}. Recorded execution errors: {errors}.",
        "",
        "| Target | Wording | Trials | Success rate | Wrong-hole rate | Δ success (pp) | Δ wrong-hole (pp) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for hole in ("Overall", *HOLES):
        baseline = None
        for tier in TIERS:
            rows = ([row for h in HOLES for row in matched[tier, h]] if hole == "Overall"
                    else matched[tier, hole])
            if not rows:
                lines.append(f"| {hole} | {tier} | 0 | — | — | — | — |")
                continue
            successes = sum(row["success"] for row in rows)
            wrong = sum(row["wrong_hole_insertion"] for row in rows)
            n = len(rows)
            rates = (100 * successes / n, 100 * wrong / n)
            if baseline is None:
                baseline = rates
            change = tuple(rate - base for rate, base in zip(rates, baseline))
            lines.append(f"| {hole} | {tier} | {n} | {rates[0]:.1f}% ({successes}/{n}) | "
                         f"{rates[1]:.1f}% ({wrong}/{n}) | {change[0]:+.1f} | {change[1]:+.1f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory from src/evaluate.py")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    results = {path.stem: json.loads(path.read_text(encoding="utf-8"))
               for path in (args.run / "episodes").glob("*.json")}
    print(comparison(manifest["scenes"], results))


if __name__ == "__main__":
    main()
