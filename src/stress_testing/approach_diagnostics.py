"""Evaluation-only diagnostics for grasp retention and instructed-hole approach."""

import numpy as np

from src.demonstrator.demonstrator import TARGET_HOLES


class ApproachDiagnostics:
    def __init__(self, score, *, trajectory=False):
        self.score = score
        self.minima = np.full(len(TARGET_HOLES), np.inf)
        self.held_samples = 0
        self.trajectory = [] if trajectory else None

    def update(self):
        score = self.score
        if not score.lifted or score.dropped or not score.env.bilateral_peg_contact():
            return
        tip = score.peg_tip
        centers = np.asarray(score.centers)
        self.held_samples += 1
        if self.trajectory is not None:
            self.trajectory.append([float(score.env.data.time), *(tip * 1000).tolist()])
        eligible = np.abs(centers[:, 2] - tip[2]) <= .020
        xy = np.linalg.norm(centers[:, :2] - tip[:2], axis=1)
        self.minima[eligible] = np.minimum(self.minima[eligible], xy[eligible])

    def result(self, official):
        score = self.score
        retained = score.lifted and not score.dropped
        distances = self.minima if retained else np.full_like(self.minima, np.inf)
        index = int(np.argmin(distances))
        distance = distances[score.target_idx]
        wrong = bool(np.any(np.delete(distances, score.target_idx) <= .010))
        approached = TARGET_HOLES[index] if distances[index] <= .010 else None
        if official["success"]:
            stage = None
        elif official["force_limit_violation"]:
            stage = "excessive_contact_force"
        elif official["wrong_hole_insertion"]:
            stage = "wrong_hole_insertion"
        elif not score.lifted:
            stage = "grasp_failure"
        elif score.dropped:
            stage = "transportation_drop"
        elif wrong and distance > .010:
            stage = "wrong_hole_approach"
        elif distance > .010:
            stage = "transportation_failure"
        elif distance > .002:
            stage = "alignment_failure"
        else:
            stage = "insertion_failure"
        row = {"grasp_retained": bool(retained), "held_samples": self.held_samples,
               "correct_hole_approach": bool(distance <= .010), "wrong_hole_approach": wrong,
               "correct_approach_5mm": bool(distance <= .005), "correct_approach_2mm": bool(distance <= .002),
               "min_target_xy_mm": float(distance * 1000) if np.isfinite(distance) else None,
               "approached_hole": approached, "diagnostic_failure_stage": stage,
               "measurement_status": ("dropped" if score.dropped else "measured" if np.isfinite(distance)
                                      else "no_held_sample_in_vertical_window")}
        if self.trajectory is not None:
            row["held_peg_trajectory_mm"] = self.trajectory
            row["hole_centers_mm"] = (np.asarray(score.centers) * 1000).tolist()
        return row
