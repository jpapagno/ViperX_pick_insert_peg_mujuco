"""Matched checkpoint comparisons and configurable plateau decisions."""
from collections import Counter

import numpy as np

from src.demonstrator.demonstrator import TARGET_HOLES


RATE_KEYS = ("grasp", "alignment", "insertion", "success")
RATE_SOURCE = ("grasp_success", "alignment_success", "insertion_success", "success")


def metrics(rows):
    if not rows or any(row["failure_mode"] == "execution_error" for row in rows):
        return None

    def summary(group):
        def percentile(key, quantile):
            vals = [row[key] for row in group if row.get(key) is not None]
            return float(np.quantile(vals, quantile)) if vals else None

        return {
            **{key: float(np.mean([row[source] for row in group]))
               for key, source in zip(RATE_KEYS, RATE_SOURCE)},
            "depth_mm": percentile("max_insertion_depth_mm", .5),
            "lateral_mm": percentile("lateral_alignment_error_mm", .5),
            "tilt_deg": percentile("peg_orientation_error_deg", .5),
            "median_force_N": percentile("peak_contact_force_N", .5),
            "p90_force_N": percentile("peak_contact_force_N", .9),
            "max_force_N": percentile("peak_contact_force_N", 1),
            "force_violations": sum(row.get("force_limit_violation", row["peak_contact_force_N"] > 15)
                                    for row in group) / len(group),
            "failure_modes": dict(Counter(row["failure_mode"] for row in group if row["failure_mode"])),
            "episodes": len(group),
        }

    return {**summary(rows), "by_hole": {
        hole: summary(group) for hole in TARGET_HOLES
        if (group := [row for row in rows if row["target_hole"] == hole])}}


def compare(before, after, thresholds):
    gains, regressions = [], []

    def test(key, higher, gain, regression):
        old, new = before.get(key), after.get(key)
        if old is None or new is None:
            return
        delta = (new - old) * (1 if higher else -1)
        if gain is not None and delta > 0 and delta + 1e-9 >= gain:
            gains.append(key)
        if delta < -regression - 1e-9:
            regressions.append(key)

    for key in RATE_KEYS:
        test(key, True, thresholds["rate_gain"] if key != "success" else None,
             thresholds["allowed_rate_regression"])
    test("force_violations", False, None, thresholds["allowed_rate_regression"])
    test("depth_mm", True, thresholds["depth_gain_mm"], thresholds["allowed_depth_regression_mm"])
    test("lateral_mm", False, thresholds["lateral_gain_mm"], thresholds["allowed_lateral_regression_mm"])
    force = before.get("p90_force_N")
    if force is not None:
        test("p90_force_N", False, force * thresholds["p90_force_gain_fraction"],
             force * thresholds["allowed_force_regression_fraction"])
    return {"gains": gains, "regressions": regressions, "improved": bool(gains and not regressions)}


def changing_holes(before, after, thresholds):
    return [hole for hole in TARGET_HOLES
            if hole in before["by_hole"] and hole in after["by_hole"]
            and compare(before["by_hole"][hole], after["by_hole"][hole], thresholds)["gains"]]
