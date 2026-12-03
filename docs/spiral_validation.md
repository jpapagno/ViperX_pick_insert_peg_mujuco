# Spiral recovery validation

## Controller changes

- Keep the existing descent, release at 22 mm, 3 N retract guard, and 30 s / 15 N stop checks. Use a rolling window of 16 depth readings at 50 Hz, spanning 0.30 s. Before confirmed entry, a gain in depth below 0.5 mm triggers one spiral centered at the measured stalled tip.
- Use the analytic arc length of an Archimedean spiral with 0.5 mm pitch and 3 mm maximum radius. Invert it by bisection to advance 0.10 mm of arc per active 20 ms control tick (5 mm/s). Clamp the final sample to the radius limit.
- Pass the spiral XY reference and measured tip height minus 2 mm to the same Cartesian feedback controller. Zero the accumulated Z correction at search start and freeze its integral during search so accumulated tracking error cannot add sustained downward pressure. The XY PI, proportional Z feedback, orientation feedback, tip-to-TCP transform, IK, and dynamic bias compensation stay active.
- When the prior control interval exceeds 3 N, pause the spiral and override the downward reference with a Z retract of 0.10 mm relative to the measured tip. The existing 15 N hard stop and 30 s timeout still take precedence.
- At 2 mm measured depth, rebase the insertion reference on the measured tip and resume the existing descent and release. Keep the recovered XY reference so the controller does not pull the peg back toward the stalled approach axis. If the spiral reaches its radius limit without entry, end the trial.

## Docker results

MuJoCo 3.17.0, home keyframe, nominal scene, one run per row. The command-offset tests shift the right-hole target along world Y while scoring against the actual opening. The physics timestep, contact parameters, fixture geometry, actuator gains, and IK implementation were held fixed. Baselines were run before editing the controller. Depth is measured at episode end, including settling after release on successful runs.

| Controller | Target | Y offset (mm) | Success | Peak (N) | Final depth (mm) | Duration (s) | Spiral | Resumed |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| Baseline | Left | 0 | Yes | 0.6727 | 25.1093 | 18.18 | No | No |
| Baseline | Middle | 0 | Yes | 0.6735 | 25.1085 | 17.68 | No | No |
| Baseline | Right | 0 | Yes | 0.9640 | 25.1087 | 17.20 | No | No |
| Baseline | Right | +2.0 | No | 3.1263 | 0.0589 | 30.00 | No | No |
| Spiral | Left | 0 | Yes | 0.6727 | 25.1093 | 18.18 | No | No |
| Spiral | Middle | 0 | Yes | 0.6735 | 25.1085 | 17.68 | No | No |
| Spiral | Right | 0 | Yes | 0.9640 | 25.1087 | 17.20 | No | No |
| Spiral | Right | −1.0 | Yes | 8.2800 | 25.1087 | 20.98 | Yes | Yes |
| Spiral | Right | +2.0 | No | 12.5019 | −0.9817 | 23.68 | Yes | No |

The trajectory check verified 568 samples over a 56.7406 mm arc, including the shorter final increment. At −1.0 mm, search began at 11.28 s and 0.028 mm depth, detected entry at 2.130 mm, then resumed descent and released at 22.039 mm. At +2.0 mm, search began at 11.30 s and 0.023 mm depth, exhausted its radius, and ended below the force limit. The measured tip came within 0.4331 mm of the hole center and reached only 0.1877 mm below the opening. The closest approach still exceeded the nominal 0.25 mm radial clearance, consistent with the peg riding the rim instead of entering.

To replay from PowerShell at the project root with the container up:

```powershell
Get-Content -Raw docs/spiral_probe.py | docker exec -i -w /workspace/src mujoco_sim python3 -u - --offset-mm 2 -1
```
