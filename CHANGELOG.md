# Right-hole demonstrator changelog

## Baseline (2026-12-01)

- Existing WSL working tree based on 29d5bf8, including its pre-existing modifications. No controller or physics changes.
- Docker image viperx_pick_insert_peg_mujuco-mujoco-dev:latest (39e0ab20681a), CPU headless, right hole, home keyframe, no randomization or seed.
- First Docker launch used python, which the image does not provide. It exited before simulation. The baseline used python3 and the existing execute_trial entry point without rendering.
- Final depth -0.8303 mm (tip above opening), offset 1.1056 mm, peak normal force 15.0953 N, stopped at 11.6600 simulated seconds. Failed to insert and exceeded the force limit. No release. Raw output retained in output/docs-cleanup-archive/right-hole-trials/baseline.log.
- Peg tilt was 5.3 degrees at pre-insertion (3.7 before lowering). Descent stalled at -1.2 mm depth and about 1.0 mm lateral offset. On the first spiral retract, the shoulder target changed by +3.266 degrees and interval peak normal force rose from 1.92 N to 15.10 N.
- Hypotheses, in order: preserve the actuator command across the spiral handoff to avoid the force spike, close the orientation loop to reduce tilt before contact, and improve lateral tracking to reduce rim offset. Each needs an independent evaluation after reviewing the assignment requirements.

## Baseline phase diagnostics (2026-12-01)

- Repeated the same deterministic Docker baseline with a read-only Python wrapper that recorded the state at each phase boundary. No implementation or physics changes. Raw output retained in output/docs-cleanup-archive/right-hole-trials/baseline-phases.log.
- After grasp and lift, peg tilt was 2.12 and 3.35 degrees, respectively. The tip rose 44.32 mm during lift. The tip moved 2.28 mm relative to the TCP between lift and the pre-insertion waypoint. At that waypoint, offset was 0.462 mm and tilt was 5.31 degrees. At the insertion stall, offset was 0.993 mm and tilt was 8.43 degrees, with a 2.700 N peak up to that point.
- Final depth -0.8303 mm, peak 15.0953 N, termination 11.6600 s. Same rim stall and first spiral retract force violation. No release. This repetition verifies the measurements for the same input and contributes zero distinct seeded trials.

## Gravity probe (2026-12-01)

- After reading docs/project_requirements.txt, tested software gravity feedforward without changing the physics, gains, or action interface. All outgoing arm targets changed from q to q + qfrc_bias/kp. Expected reduced shoulder sag and smoother handoff.
- Baseline: -0.8303 mm, 15.0953 N, 11.6600 s, rim stall and overload. Probe: apparent depth 30.1087 mm relative to the rim, but 132.0037 mm lateral offset with peg still at its start, so no insertion; 0 N, 10.7600 s, failed grasp/lift and pre-insertion waypoint. Nominal start, no seed.
- Rejected blanket compensation. Applying a correction to already compensated hold targets is invalid. The uncompensated baseline also relied on substantial sag to reach the 15 mm grasp depth from a 5 mm command. Preserved gravity_probe.py and gravity-probe.log.

## Right-hole feedback controller (2026-12-01)

- Replaced the right-hole path with measured peg-tip and peg-axis feedback. Preserved all MJCF, gains, joint limits, force sampling and 50 Hz position actions. The assignment explicitly permits true-pose feedback and changes to the scripted algorithm. The other target paths retain the original controller.
- Apply qfrc_bias/kp once to each new IK solution, instead of adding no feedforward in the original path or adding it again to hold commands as the rejected probe did. Grasp target changed from 5 to 15 mm below the peg top, with a 0.30 s approach settle before the unchanged 0.50 s closure. Lift remains 80 mm, with lift speed 150 -> 100 mm/s. Carry remains 80 mm/s, horizontal then vertical to +15 mm. Pre-insertion settling changed from a 0.30 s tolerance dwell to 1.50 s of feedback.
- Carry position P/I changed from 0.5/2.5 to 0.6/4.0 with integral cap 50 -> 20 mm. One-shot tilt correction (10 degree limit) changed to continuous peg-axis feedback, P/I 0.8/4.0 with a 0.12 rad integral cap per axis. The tip-to-TCP offset is measured each step.
- Retained the 10 mm/s free-space descent until 2 mm above the rim. Replaced the old direct-insert plus retract/move/press spiral path for the right hole with one continuous pose loop, a 4 mm/s near-rim descent and 5 mm/s reference retraction if the preceding interval peak exceeds 3 N. This removes the observed handoff discontinuity. Changed the physical release trigger from 15 to 22 mm and retained the 0.50 s open hold. The 23 mm reference floor gives 1 mm of tracking margin to reach 22 mm actual depth.
- Hypothesis: gravity feedforward and continuous position/axis feedback keep the peg centered and upright through the entry, so the right hole can be entered without the discontinuous spiral handoff. The original spiral's first retract was measured in the baseline. The right-hole policy now relies on true pose alignment and has no spiral fallback.
- Original baseline: -0.8303 mm, 15.0953 N, 11.6600 s, rim stall and overload. Nominal trial with feedback: 25.1085 mm final depth, 0.0128 mm radial offset, 1.1933 N, 17.2000 s, success. Release began at 22.0503 mm. Raw result retained in feedback-01.log. Retained as candidate for seeded verification.
- Seed evaluator uses NumPy default_rng per episode. Sampled independent uniform ranges: peg start X/Y and fixture X/Y +/-1 mm, fixture yaw +/-0.5 degrees, mass scale 0.95-1.05, peg-hole friction 0.47-0.53 and peg-finger friction 0.77-0.83. Right clearance remains 0.25 mm. Logs record draws and score terminal depth/offset, whole-episode peak force and simulated time. This set verifies the right-hole demonstrator only.

## Seeded acceptance run (2026-12-01)

- Retained the right-hole feedback controller after 10 consecutive successes across seeds 101-110. All trials started from independently sampled scenes, used one unchanged controller, and reached 22 mm before release. The listed depth is measured after release. Baseline was 0/1 at nominal, -0.8303 mm, 15.0953 N and 11.6600 s.
- From the WSL project root, reproduce headless with:

```sh
docker run --rm --entrypoint python3 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/workspace -v "$PWD:/workspace:ro" viperx_pick_insert_peg_mujuco-mujoco-dev /workspace/output/docs-cleanup-archive/right-hole-trials/feedback_probe.py --jobs 5 101 102 103 104 105 106 107 108 109 110
```

| Seed | Actual depth (mm) | Episode peak (N) | Episode time (s) | Right-hole result | Failure reason |
| --- | ---: | ---: | ---: | --- | --- |
| 101 | 25.10877 | 1.04275 | 17.2 | Pass | None |
| 102 | 25.10837 | 0.87965 | 17.2 | Pass | None |
| 103 | 25.10904 | 1.12625 | 17.22 | Pass | None |
| 104 | 25.10855 | 1.12983 | 17.18 | Pass | None |
| 105 | 25.10908 | 1.28464 | 17.18 | Pass | None |
| 106 | 25.10862 | 1.07112 | 17.2 | Pass | None |
| 107 | 25.10859 | 0.97703 | 17.2 | Pass | None |
| 108 | 25.10876 | 1.03041 | 17.18 | Pass | None |
| 109 | 25.10856 | 1.08852 | 17.2 | Pass | None |
| 110 | 25.10877 | 1.28144 | 17.2 | Pass | None |

Full sampled values and diagnostics: output/docs-cleanup-archive/right-hole-trials/feedback-seeded-01.jsonl. This is a targeted 10-trial acceptance run at nominal right clearance; the ranges above define its scope. Neither the middle nor left hole was evaluated.

## Nominal IK and actuator audit (2026-12-01)

- Replayed the retained controller through execute_trial with read-only forward-kinematics checks after each of 810 IK calls. The 95th percentile IK position residual was 0.092 mm and the orientation residual was 0.0021 degrees, compared with a 15.237 mm desired-to-measured TCP position deviation across motion. Worst-case IK residual was 7.704 mm, so IK error was also present on some commands. The nominal replay matched the earlier result, including release at 22.0503 mm and final depth 25.1085 mm, peak force 1.1933 N and completion at 17.2000 s. Success, no failure reason. This replay does not add to the seeded streak. Raw measurements: output/docs-cleanup-archive/right-hole-trials/feedback-ik-audit.jsonl.
