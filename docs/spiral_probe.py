"""Replay nominal and command-offset insertion trials inside the Docker container."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

import demonstrator
from environment import Environment


def run(hole, offset_mm):
    env = Environment()
    hole_position = demonstrator.hole_position
    opening = hole_position(env, hole)
    offset = np.array([0.0, offset_mm / 1000, 0.0])

    def shifted_hole(env, name):
        return hole_position(env, name) + offset

    samples = []

    def record_step():
        delta = opening - demonstrator.peg_tip(env)
        samples.append((env.data.time, np.linalg.norm(delta[:2]), delta[2]))

    env.on_step = record_step
    output = StringIO()
    with patch.object(demonstrator, "hole_position", shifted_hole), redirect_stdout(output):
        demonstrator.execute_trial(env, hole)
    log = output.getvalue()
    print(log, end="")
    delta = opening - demonstrator.peg_tip(env)
    depth_mm = 1000 * delta[2]
    xy_mm = 1000 * np.linalg.norm(delta[:2])
    success = depth_mm >= 20 and xy_mm < 2 and not env.force_limit_exceeded and env.data.time <= 30
    activated = "Spiral activated" in log
    resumed = "Resuming insertion" in log
    if activated and not resumed:
        start_line = next(line for line in log.splitlines() if line.startswith("Spiral activated"))
        start_time = float(start_line.split()[3])
        search = np.asarray(samples)
        search = search[search[:, 0] >= start_time - 1e-9]
        if len(search):
            print(
                f"Failed search: closest XY={1000 * min(search[:, 1]):.4f} mm, "
                f"deepest tip={1000 * max(search[:, 2]):.4f} mm."
            )
    print(
        f"{hole} offset={offset_mm:+.2f} mm success={success} "
        f"peak={env.peak_contact_force_n:.4f} N depth={depth_mm:.4f} mm "
        f"time={env.data.time:.2f} s xy={xy_mm:.4f} mm "
        f"spiral={activated} resumed={resumed}",
        flush=True,
    )


def check_trajectory():
    offsets = np.array(list(demonstrator.spiral_offsets(Environment.control_dt)))
    radius = np.linalg.norm(offsets, axis=1)
    scale = 0.0005 / (2 * np.pi)
    theta = radius / scale
    np.testing.assert_allclose(offsets[:, 0], radius * np.cos(theta), atol=1e-12)
    np.testing.assert_allclose(offsets[:, 1], radius * np.sin(theta), atol=1e-12)
    arc = scale / 2 * (theta * np.sqrt(1 + theta**2) + np.arcsinh(theta))
    increments = np.diff(np.r_[0, arc])
    np.testing.assert_allclose(increments[:-1], 0.005 * Environment.control_dt, atol=2e-11)
    assert 0 < increments[-1] <= 0.005 * Environment.control_dt
    np.testing.assert_allclose(radius[-1], 0.003, atol=1e-12)
    print(f"Spiral geometry verified: {len(offsets)} samples, {arc[-1] * 1000:.4f} mm total arc.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-mm", type=float, nargs="+", default=[2.0])
    parser.add_argument("--skip-nominal", action="store_true")
    args = parser.parse_args()
    if hasattr(demonstrator, "spiral_offsets"):
        check_trajectory()
    if not args.skip_nominal:
        for hole in demonstrator.TARGET_HOLES:
            run(hole, 0.0)
    for offset in args.offset_mm:
        run("right", offset)
