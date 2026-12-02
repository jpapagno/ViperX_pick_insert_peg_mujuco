"""Evaluate the right-hole demonstrator in fresh nominal or seeded scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import io
import json
import math

import mujoco
import numpy as np

from demonstrator import execute_trial, hole_position, peg_tip
from environment import Environment


class TrialEnvironment(Environment):
    def __init__(self, seed):
        self.variation = {}
        if seed is not None:
            rng = np.random.default_rng(seed)
            for field, low, high in (
                ("peg_x_mm", -1, 1), ("peg_y_mm", -1, 1),
                ("fixture_x_mm", -1, 1), ("fixture_y_mm", -1, 1),
                ("fixture_yaw_deg", -0.5, 0.5), ("peg_mass_scale", 0.95, 1.05),
                ("peg_hole_friction", 0.47, 0.53), ("peg_finger_friction", 0.77, 0.83),
            ):
                self.variation[field] = float(rng.uniform(low, high))
        super().__init__()
        if self.variation:
            values = self.variation
            fixture = self.model.body("fixture")
            fixture.pos[:2] += 0.001 * np.array([values["fixture_x_mm"], values["fixture_y_mm"]])
            yaw = math.radians(values["fixture_yaw_deg"])
            fixture.quat[:] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            peg_body = self.model.body("peg")
            peg_body.mass[:] *= values["peg_mass_scale"]
            peg_body.inertia[:] *= values["peg_mass_scale"]
            self.model.geom("peg").friction[0] = values["peg_finger_friction"]
            for geom in self._fixture_geoms:
                self.model.geom_friction[geom, 0] = values["peg_hole_friction"]
            mujoco.mj_setConst(self.model, self.data)

    def reset(self):
        observation = super().reset()
        if not self.variation:
            return observation
        start = self.model.joint("peg_free").qposadr[0]
        self.data.qpos[start:start + 2] += 0.001 * np.array(
            [self.variation["peg_x_mm"], self.variation["peg_y_mm"]]
        )
        mujoco.mj_forward(self.model, self.data)
        return self._observation(0.0)


def run(seed):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        env = TrialEnvironment(seed)
        execute_trial(env, "right")
    tip = peg_tip(env)
    distances = {
        name: float(np.linalg.norm(tip[:2] - hole_position(env, name)[:2]))
        for name in ("left", "middle", "right")
    }
    nearest = min(distances, key=distances.get)
    depth = float(hole_position(env, "right")[2] - tip[2])
    entered = nearest if distances[nearest] <= 0.00025 and depth >= 0.002 else None
    failures = []
    if entered != "right":
        failures.append("wrong hole" if entered else "right hole not entered")
    if depth < 0.020:
        failures.append("insufficient depth")
    if env.force_limit_exceeded:
        failures.append("force limit")
    if env.data.time > 30.0 + 1e-8 or (env.data.time >= 30.0 - 1e-8 and failures):
        failures.append("timeout")
    return {
        "seed": seed, "sampled_values": env.variation, "target_hole": "right",
        "hole_entered": entered, "success": not failures,
        "insertion_depth_mm": 1000 * depth, "offset_mm": 1000 * distances["right"],
        "episode_time_s": env.data.time, "peak_contact_force_N": env.peak_contact_force_n,
        "failure_mode": ", ".join(failures) or None, "diagnostics": log.getvalue().splitlines(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(run, args.seeds or [None]):
            print(json.dumps(result), flush=True)
