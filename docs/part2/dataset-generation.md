# Part 2 change log and validation

## A. Nominal baseline

Ran the working checkout before changes with MuJoCo 4.1.0 and Mink 1.4.0. All three nominal trials released near the controller’s 22 mm target and settled about 25.11 mm below the opening.

| Hole | Settled depth (mm) | Peak normal force (N) | Duration (s) |
| --- | ---: | ---: | ---: |
| Left | 25.1095 | 0.6752 | 18.32 |
| Middle | 25.1100 | 0.6746 | 17.88 |
| Right | 25.1091 | 1.2134 | 17.42 |

## B. Physics randomization

Scene sampling uses explicit YAML ranges and independent seed streams. Every reset restores the compiled nominal fields before applying the episode values. Peg offsets apply to the home free joint. The fixture’s attached hole sites move with it. The mass and inertia are scaled together and MuJoCo derived constants are recomputed. Gain and bias terms scale together for each arm actuator. The controller reads the live gains after reset. Training keeps the 14,550 gripper gain and the existing contact rules.

With seed 42, five isolated middle-hole trials tested peg position, fixture pose, friction, mass, and arm gains/damping. All exceeded 25.10 mm settled depth at 0.673–0.742 N. The checks reproduced identical parameters with the same seed and different ones with seed 43, restored nominal fields between trials, and confirmed the peg sat upright at its original height. MuJoCo contact data reported 0.435019 for the randomized fixture surfaces and 0.899326 for the finger pads. The peg–table contact stayed at 0.4.

The ranges are engineering assumptions for the initial distribution. Friction and mass vary around the PLA/contact model, while millimeter-scale pose errors and independent ±10% actuator changes test modest setup and tracking variation. Part 7 is the place to estimate actuator uncertainty from recordings.

## C. Visual randomization

Added six procedural table finishes, five fixture finishes, and five peg finishes from original procedural PNGs. Materials affect appearance only. The key light uses a directional placement and approximate temperature-dependent RGB with a 5500 K reference. Camera translation uses the baseline camera rotation to map into the parent frame, and rotation is composed after the nominal camera pose. The distractor primitives are visual-only, spaced at least 80 mm apart and outside the nominal task corridor.

Inspected front previews for several seeds and wrist previews during handoff and insertion. The home wrist view is partly occupied by the gripper and black background. During the task the wrist shows the held peg and fixture, with expected occlusion from the fingers and shadows. Texture patterns are deliberately subtle to preserve contrast around the openings. Example images are under `output/part2/visual_checks`.

An independent check over 100 seeds matched both translations and rotations against SciPy's camera-local Euler composition. It also verified camera fields and parent bodies, visual-only distractor collision masks, spacing and world positions. At the dataset milestones, visual-only traces matched their nominal equivalents in all state, action, and simulator-pose rows.

The YAML variation interface also compiled an external texture and mesh, applied the original actuator gain, and delayed a gripper command by a sampled 25 ms (quantized to the 2 ms physics step). A MuJoCo ray cast measured a 10.4080 mm bore radius after sampling a 0.4080 mm right-hole clearance. These variation settings remain outside the training configuration.

## D. Combined randomization

The seed 42 triplet started with identical joint states, camera positions, and hole-site positions across targets. Left, middle and right reached settled depths of 25.1085, 25.1085 and 25.1090 mm with peaks of 0.7396, 0.7384 and 1.4569 N respectively. The existing feedback controller and IK policy were preserved.

## E. Recording and LeRobot

The recorder captures the joint state, applied position target and simulation pose immediately before a control action. It checks that the next recorded state matches the environment’s previous post-action state. The rendering pass reproduces each saved pose with the episode’s settings. It writes 640 × 480 RGB inputs into two H.264 MP4 streams at 50 Hz. Images are compressed with YUV 4:2:0 chroma subsampling. LeRobot decodes them into normalized CHW tensors. Only observation state, actions, task and images are supplied as learning features. Diagnostic poses and forces stay in separate traces.

Validated an initial publication and a subsequent append with local LeRobot 0.4.4 and its v3 format. Both cameras decoded, episode boundaries and timestamps matched, task strings survived, and the first, second and last checked samples matched their original float32 vectors. Frame counts and video cadence are verified for each encoded stream. The two smoke episodes have 916 and 855 frames per camera.

The exporter targets the installed 0.4.4 API. Its small pre-encoded video adapter uses the pinned writer’s streaming handoff so workers can render in parallel. The writer finalizes and validates a staged copy before replacing the published dataset. The attempt journal and saved traces permit restarting without duplicating previously published episodes.

LeRobot's policy feature conversion produced two CHW camera tensors at `(3, 480, 640)` and seven-value state and action features. The installed `SmolVLAConfig` accepted the feature specification without loading weights or starting training.

## F. Generation and evaluation

The quota allocates 10/20/20/50 episodes per hole across nominal/physics/visuals/combined at the 300-episode target. The distribution prioritizes joint environmental shifts while retaining examples of either axis in isolation. The 30-episode and 150-episode stages exercise export and reserve enough initial diversity to test training later. Instruction variants share the same schedule across holes and use a separate seed stream from the scene parameters. Every block of ten per category and hole uses seven standard instructions with the two alternatives alternating between one and two each.

The training set accepts only assigned-hole insertions reaching 20 mm within 30 seconds and staying within 15 N for the whole episode. Force is the per-substep sum of peg–fixture normal forces, maximized across the episode. Recovery maneuvers are eligible. Keeping failed rollouts as behavior-cloning targets could teach the failed behavior, so those rollouts stay in the attempt and trace archives. The summary reports raw success rates and peak-force quantiles by hole and category, with sampled parameter quantiles before and after filtering.

Run with the repository’s Python environment.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend cpu -r requirements.txt
.\.venv\Scripts\python.exe -m src.episode_generation.generate_dataset --episodes 300 --milestones 30 150 --output output/part2/training --workers 12
.\.venv\Scripts\python.exe src/evaluate.py --variations docs/part2/part2-validation.yaml --episodes 1 --policy demonstrator --output output/part2/validation
```

Use the same generator command with `--resume` to continue from an existing output. `--max-attempts` caps cumulative attempts. The separate validation YAML uses high-bit seeds outside the training namespace and reserved wording. All target holes for one validation seed remain together.

The generation report is `output/part2/training/summary.json`. It records the latest verified publication count, attempt breakdown, elapsed runtime and dataset storage size. The dataset directory contains the published LeRobot artifact. No VLA training was performed.

The 30-episode milestone had 30 successes in 30 attempts and matched all 12 hole/category quotas. Each camera stream contained 26,768 frames at 50 Hz, and the published dataset occupied 247,704,856 bytes. The first and last episodes loaded through LeRobot, and their boundary state/action rows matched the saved traces. A direct render and a pose-reconstructed render were pixel-identical in both views at the checked timestep.

The 150-episode milestone had 150 successes in 153 attempts across the 12 quotas. Each camera contained 134,118 frames, and the published dataset occupied 1,282,573,209 bytes. The full audit compared all exported state and action rows with their pre-action traces and checked the frame timestamps and counts on every video shard. It decoded and compared 39 frames per camera against fresh renders at the recorded poses. The highest frame-average RGB error was 1.51 on a 0–255 scale. These checks can be repeated with `python -m src.episode_generation.validate_dataset --output output/part2/training --episodes 150` while that milestone is the published dataset. The saved audit JSON remains available after the next publication.

The held-out matched triplet succeeded at all three holes with peak forces of 0.807, 0.807 and 1.240 N. The first training failure was a physics-only right-hole attempt. The controller exhausted its spiral radius after stalling on the opening, with a 13.64 N peak and zero confirmed insertion. Its metadata and trajectory were retained.

The default Docker image includes the dataset dependencies. To retain the part2-python entry point, build with `docker build --build-arg INSTALL_PART2=true -t viperx-part2 .` and invoke `part2-python` inside the container. Mount the desired output directory for persistence and pass the existing NVIDIA graphics capabilities for EGL rendering.

The default Docker image built and rendered a 640 × 480 RGB frame through GPU EGL. The first full exporter build hit the transitive Linux `evdev` dependency’s requirement for a C compiler. The Dockerfile now installs that compiler and its headers in the optional Part 2 build.

The full image rebuilt with MuJoCo 4.1.0 and LeRobot 0.4.4. A capped Docker smoke run published three episodes. Resuming appended three more and preserved the original episode IDs and ordering. A separate injected interruption preserved the published dataset while a staged export was incomplete. The retry restored the previous publication and appended the new episode only once.

## Final 300-episode result

The final LeRobot v3 dataset contains 100 episodes per hole and 268,551 frames per camera at 50 Hz. Each hole has 10 nominal, 20 physics-only, 20 visuals-only and 50 combined episodes. Each hole uses 70 standard instructions and 16 and 14 of the two alternatives. The 300 accepted episodes span 103 scene seeds, with 97 complete matched triplets. Twelve accepted episodes used spiral recovery.

| Attempt grouping | Successful / attempted | Raw success rate | Median peak (N) | 90th percentile peak (N) | Max peak (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 300 / 304 | 98.68% | 0.675 | 1.213 | 13.943 |
| Left | 100 / 100 | 100.00% | 0.675 | 0.763 | 2.408 |
| Middle | 100 / 100 | 100.00% | 0.675 | 0.758 | 1.707 |
| Right | 100 / 104 | 96.15% | 1.213 | 2.230 | 13.943 |
| Nominal | 30 / 30 | 100.00% | 0.675 | 1.213 | 1.213 |
| Physics only | 60 / 61 | 98.36% | 0.674 | 0.800 | 13.635 |
| Visuals only | 60 / 60 | 100.00% | 0.675 | 1.213 | 1.213 |
| Combined | 150 / 153 | 98.04% | 0.700 | 1.734 | 13.943 |

All four failures were right-hole rim stalls, one in physics-only and three in combined. Their searches exhausted the 3 mm spiral radius without reaching confirmed entry. All stayed below the force limit, and the highest accepted force was 4.352 N. Filtering therefore removed 3.85% of right-hole attempts, with no removals from the other holes. The sample of four failures is too small to attribute them to a particular randomized parameter. Attempt metadata, state/action traces and representative failure video remain outside the training dataset.

The run took 954.6 seconds on the local workstation, including rendering and publication, for 18.9 accepted episodes per wall-clock minute. The published dataset occupies 2,613,083,584 bytes and represents 89.5 minutes of simulation per camera. The final audit checked every exported joint state, action, task index and timestamp, all 15 video shard timelines, and 39 decoded frames per camera against their source poses. It cross-checked all 304 attempt records and verified the failed IDs were excluded. The maximum frame-average RGB difference from the source render was 1.51 out of 255. The full raw and sampled-parameter summary is in `output/part2/training/summary.json`, with audit evidence in `output/part2/training/audit-300.json`.
