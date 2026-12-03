# ViperX submission video sources

The video uses archived MuJoCo footage and existing project figures. The dataset chart, readouts and titles were composed from the sources below. [storyboard.json](storyboard.json) records all source paths, source in/out times, playback layouts and narration.

## Visuals

| Video time | Source | Context |
| --- | --- | --- |
| 0:00, 0:22, 1:53 | [scripted-demonstrator.mp4](../../docs/figures/scripted-demonstrator.mp4) | Successful scripted middle-hole insertion, excerpted and time-compressed where needed. |
| 0:10 | [collision-geometry-approximation.png](../../docs/figures/collision-geometry-approximation.png) | Eight-facet illustration with a numeric comparison to the 64-facet fixture. |
| 0:15 | [Original grasp](../../docs/figures/gripper-validation-original.mp4), [deeper grasp](../../docs/figures/gripper-validation-lower.mp4) | Single matched nominal axial-load trial at each grasp depth. |
| 0:22 | [demonstrator-ablation.png](../../docs/figures/demonstrator-ablation.png) | Cumulative ablation figure with the successful scripted rollout beside it. |
| 0:30, 0:35, 0:40, 1:35, 1:43 | [Front camera chunk](../../output/part2/training/dataset/videos/observation.images.front/chunk-000/file-000.mp4), [wrist camera chunk](../../output/part2/training/dataset/videos/observation.images.wrist/chunk-000/file-000.mp4) | Recorded training demonstrations. Attempt 000004 is physics-only, 000011 visual-only, and 000015 and 000018 combined. Episode membership and camera intervals come from [attempt IDs](../../output/part2/training/dataset/attempt_ids.json), [episode records](../../output/part2/training/episodes.json) and the [exported Parquet metadata](../../output/part2/training/dataset/meta/episodes/chunk-000/file-000.parquet). |
| 0:45 | [policy-architecture.png](../../docs/figures/policy-architecture.png) | Existing project architecture diagram. |
| 0:52, 1:10 | [Left](../../output/part3/evaluation/action_chunking/videos/h5/left-73021001.mp4), [middle](../../output/part3/evaluation/action_chunking/videos/h5/middle-73021001.mp4), [right](../../output/part3/evaluation/action_chunking/videos/h5/right-73021001.mp4) | Archived horizon-five SmolVLA checkpoint comparison. All three share seed 73021001 and the same initial conditions. The middle replay is zoomed for the failed insertion. These clips precede the dedicated Part 5 and matched-instruction submission suites. |
| 1:18 | [simplified-hour03-left-04.mp4](../../output/part4_policy_videos/simplified-hour03-left-04.mp4) | Learned gated residual, hour three. This replay exceeded the force limit, as recorded in [replays.json](../../output/part4_policy_videos/replays.json). |
| 1:26 | [D2 middle replay](../../output/part4_extended/demonstrator_oracle/D2/videos/middle-73021001.mp4) | Privileged bounded demonstrator oracle, successful diagnostic replay. |

## Metrics

| Readout | Evidence |
| --- | --- |
| Force limit ≤15 N throughout, official depth ≥20 mm in ≤30 s, wrong-hole insertion fails | [Assignment PDF](../../docs/project_requirements.pdf), success rule. |
| 8 facets → 0.906 mm, 64 → approximately 0.013 mm radial error at 11 mm radius | [Technical report](../../docs/reports/ViperX_Technical_Report.pdf), page 1. The calculation is 11 × (sec(π/facets) − 1) mm. |
| 15 versus 20 mm grasp, 55.964 versus 0.067 mm displacement, 15 N axial load for 2 s | [Calibration write-up](../../docs/robot-calibration/README.md), [original CSV](../../docs/robot-calibration/gripper-trial-original.csv), [deeper-grasp CSV](../../docs/robot-calibration/gripper-trial-lower.csv). |
| 0/60 baseline → 60/60 final, with 60 matched randomized-physics trials per variant | [Ablation summary](../../output/ablation/summary.csv), randomized V0 and V9 rows. V8 also reached 60/60. |
| 300 accepted, 100 per hole, 97 matched triplets, 90% randomized | [Dataset audit](../../output/part2/training/audit-300.json) and [collection summary](../../output/part2/training/summary.json). Counts are nominal 30, physics-only 60, visual-only 60, combined 150. |
| Frozen backbone, fine-tuned action expert and projections, 7 state and 7 action values, checkpoint 109,477, horizon 5 | [Technical report](../../docs/reports/ViperX_Technical_Report.pdf), page 2, and [action chunking summary](../../output/part3/evaluation/action_chunking/action_chunking_summary.csv). The matched clips and middle timeout, 0 mm maximum depth and retained grasp come from that comparison's [episode results](../../output/part3/evaluation/action_chunking/episode_results.csv). |
| 113/129 within 5 mm (87.6%), 89/129 within 2 mm (69.0%), 26/129 target entry ≥2 mm (20.2%), 0/129 official (0.0%), 4/129 wrong-hole approaches (3.1%) | [Frozen episode snapshot](evaluation_snapshot.json) captured at 2026-12-03 22:11 UTC. Part 6 had scored 129 of 280 planned results, including 20 reused nominal records in the simulator-actuator comparison. Denominators count scored suite records. The snapshot keeps the approach flags, official success and maximum target depth from [Part 6 episode results](../../output/submission_evaluations/part6/episodes.json). [Suite report](../../output/submission_evaluations/part6/summary.md) describes the exact approach definitions. The live results may advance. |
| Ungated grasp 0/15, gated grasp 15/15, best learned residual 2/15, later results 0/15 | [Matched residual comparison](../../output/insertion_gated_simple_reward/comparison.md). Best insertion result is the hour-three checkpoint. |
| Frozen VLA 0/15, Jacobian oracle 1/15, demonstrator oracle 13/15, oracles bounded to ±0.03 rad/joint | [Demonstrator oracle comparison](../../output/part4_extended/demonstrator_oracle_comparison.csv), all-target rows D0, D3 and D2. [Jacobian feasibility](../../output/part4_extended/oracle_comparison.md), O2. The comparison table and replay label both identify privileged diagnostic feedback. |
| 14.00 training GPU-hours, 2.00 over the 12-hour cap | [Main ledger](../../output/part3/training/gpu_budget.json), 5.672478 h VLA and 7.073124 h original/gated/simplified residual. [Extended ledger](../../output/part4_extended/compute/gpu_budget.json), 0.585048 h separate residual screens. [Parallel curriculum log](../../output/part4_parallel_insertion/curriculum_progress.json), 0.666675 h active training in the separate parallel run. Sum before rounding is 13.997325 h. This uses the later run logs and excludes separately logged benchmarks and evaluations. |

## Rebuild and voice replacement

Run from the repository root with Python 3.10 or newer, Pillow and FFmpeg on PATH or the existing `imageio_ffmpeg` package. The bundled temporary voice uses Windows System.Speech with Microsoft David Desktop. Source media under `output/` must be available. Set `SUBMISSION_FFMPEG` to a binary path if needed.

```powershell
.venv/Scripts/python.exe scripts/build_submission_video.py
```

Edit the overlay values and narration in [storyboard.json](storyboard.json). The rebuild exports the timed [narration script](narration.txt) and [subtitle file](subtitles.srt). For a personal recording, start at video time zero, use the time marks in the script, and leave at least 0.3 seconds at the end. Export one continuous WAV and run from the repository root.

```powershell
.venv/Scripts/python.exe scripts/build_submission_video.py --voice-only --voice "C:/path/to/voice.wav"
```

This replaces the narration in `submission.mp4` using the silent cut as the video source. Add `--captions "C:/path/to/retimed.srt"` if your delivery changes the caption timing. Use `--preview` for a low-resolution contact sheet after visual edits.
