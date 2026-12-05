# Submission evaluation results

Frozen checkpoint `00109477`, horizon **5**, chunk size **50**, denoising steps **10**.
GPU evaluation uses the existing episode protocol, including the hard force stop.

[Run manifest and all planned seeds](manifest.json) · [Run status](progress.json)

## Diagnostic definitions

Grasp retention uses the existing lift latch (peg tip reaches 45 mm) and requires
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


## Part 6 ranges

```yaml
# Held-out seed namespace. Part 2 training uses the low 63 bits only.
variations:
  - {name: Nominal, seed: 9223372036854875808}
  - name: Clearance
    seed: 9223372036854875908
    radial_clearance_mm: &clearance {left: [0.75, 1.30], middle: [0.30, 0.75], right: [0.15, 0.40]}
  - name: Friction
    seed: 9223372036854876008
    peg_hole_friction: &hole_friction [0.32, 0.70]
    peg_finger_friction: &finger_friction [0.60, 1.00]
  - name: Mass
    seed: 9223372036854876108
    peg_mass_scale: &mass [0.65, 1.40]
  - name: Peg start
    seed: 9223372036854876208
    peg_start: &peg {x_mm: [-20, 20], y_mm: [-20, 20]}
  - name: Fixture pose
    seed: 9223372036854876308
    fixture_pose: &fixture {x_mm: [-15, 15], y_mm: [-15, 15], yaw_deg: [-8, 8]}
  - name: Latency
    seed: 9223372036854876408
    action_latency_ms: &latency [5, 60]
  # - name: Actuators
  #   seed: 9223372036854876508
  #   scene_slot: 7
  #   pending: Part 7 original and real-arm calibrated actuator models are unavailable
  # Keep the original scene IDs for the remaining matched trials.
  - name: Lighting
    seed: 9223372036854876608
    scene_slot: 8
    lighting: &lighting {intensity: [0.55, 1.45], azimuth_deg: [-180, 180], elevation_deg: [30, 86], color_temp_K: [3500, 7800]}
  - name: Textures
    seed: 9223372036854876708
    scene_slot: 9
    balanced_textures: &textures {table: 6, fixture: 5, peg: 5}
  - name: Camera pose
    seed: 9223372036854876808
    scene_slot: 10
    camera_offset: &camera
      front: {pos_mm: [[-15, 15], [-15, 15], [-15, 15]], rot_deg: [[-5, 5], [-5, 5], [-5, 5]]}
      wrist: {pos_mm: [[-5, 5], [-5, 5], [-5, 5]], rot_deg: [[-3, 3], [-3, 3], [-3, 3]]}
  - name: Distractors
    seed: 9223372036854876908
    scene_slot: 11
    balanced_distractors: &distractors {counts: [1, 2, 3], x_mm: [130, 650], abs_y_mm: [262, 365]}
  - name: Combined
    seed: 9223372036854877008
    scene_slot: 12
    radial_clearance_mm: *clearance
    peg_hole_friction: *hole_friction
    peg_finger_friction: *finger_friction
    peg_mass_scale: *mass
    peg_start: *peg
    fixture_pose: *fixture
    action_latency_ms: *latency
    lighting: *lighting
    balanced_textures: *textures
    camera_offset: *camera
    balanced_distractors: *distractors
```

Calibrated actuators reuses the nominal simulator controller and matching seeds. The separately validated real-arm Part 7 comparison is incomplete.

## Exact language prompts

- nominal · left · Insert the peg into the left hole.
- nominal · middle · Insert the peg into the middle hole.
- nominal · right · Insert the peg into the right hole.
- reworded · left · Put the peg in the hole on the left.
- reworded · middle · Put the peg in the hole at the center.
- reworded · right · Put the peg in the hole on the right.
- changed_word_order · left · Into the left hole, insert the peg.
- changed_word_order · middle · Into the middle hole, insert the peg.
- changed_word_order · right · Into the right hole, insert the peg.
- synonyms · left · Place the cylinder into the left opening.
- synonyms · middle · Place the cylinder into the middle opening.
- synonyms · right · Place the cylinder into the right opening.
- short_instruction · left · Left hole, please.
- short_instruction · middle · Middle hole, please.
- short_instruction · right · Right hole, please.
- conversational · left · Can you pick up the peg and put it in the left hole?
- conversational · middle · Can you pick up the peg and put it in the middle hole?
- conversational · right · Can you pick up the peg and put it in the right hole?

## Part6

Scored 280/280 episodes. [Suite report](part6/summary.md) · [Episode JSON](part6/episodes.json)

| Group | Episodes | Grasp | Correct approach | Approach ≤5 mm | Approach ≤2 mm | Wrong approach | Official success | Wrong-hole insertion | Median peak force (N) | P90 peak force (N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nominal | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 19/20 (95.0%) | 16/20 (80.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 3.04 | 7.54 |
| Clearance | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 15/20 (75.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 3.67 | 11.93 |
| Friction | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 16/20 (80.0%) | 1/20 (5.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.52 | 9.04 |
| Mass | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 17/20 (85.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.98 | 10.80 |
| Peg start | 20 | 17/20 (85.0%) | 12/20 (60.0%) | 8/20 (40.0%) | 6/20 (30.0%) | 1/20 (5.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 4.24 | 18.21 |
| Fixture pose | 20 | 20/20 (100.0%) | 15/20 (75.0%) | 13/20 (65.0%) | 8/20 (40.0%) | 4/20 (20.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.71 | 9.13 |
| Latency | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 18/20 (90.0%) | 11/20 (55.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.26 | 8.39 |
| Lighting | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 12/20 (60.0%) | 9/20 (45.0%) | 3/20 (15.0%) | 1/20 (5.0%) | 0/20 (0.0%) | 4.69 | 10.83 |
| Textures | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 17/20 (85.0%) | 12/20 (60.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 3.64 | 6.87 |
| Camera pose | 20 | 19/20 (95.0%) | 18/20 (90.0%) | 15/20 (75.0%) | 12/20 (60.0%) | 1/20 (5.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.74 | 7.90 |
| Distractors | 20 | 19/20 (95.0%) | 19/20 (95.0%) | 15/20 (75.0%) | 13/20 (65.0%) | 4/20 (20.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.93 | 7.36 |
| Combined | 20 | 12/20 (60.0%) | 4/20 (20.0%) | 2/20 (10.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 2.81 | 11.37 |
| Original actuators | 20 | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0.00 | 0.00 |
| Calibrated actuators | 20 | 20/20 (100.0%) | 20/20 (100.0%) | 19/20 (95.0%) | 16/20 (80.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 3.04 | 7.54 |

[alignment_thresholds.png](part6/alignment_thresholds.png) · [failure_modes.png](part6/failure_modes.png) · [peak_force_distributions.png](part6/peak_force_distributions.png) · [robustness.png](part6/robustness.png)

## Instruction Conditioning

Scored 30/30 episodes. [Suite report](instruction_conditioning/summary.md) · [Episode JSON](instruction_conditioning/episodes.json)

| Group | Episodes | Grasp | Correct approach | Approach ≤5 mm | Approach ≤2 mm | Wrong approach | Official success | Wrong-hole insertion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left | 10 | 10/10 (100.0%) | 10/10 (100.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| middle | 10 | 10/10 (100.0%) | 10/10 (100.0%) | 10/10 (100.0%) | 7/10 (70.0%) | 1/10 (10.0%) | 0/10 (0.0%) | 0/10 (0.0%) |
| right | 10 | 10/10 (100.0%) | 10/10 (100.0%) | 8/10 (80.0%) | 8/10 (80.0%) | 1/10 (10.0%) | 0/10 (0.0%) | 0/10 (0.0%) |

[confusion_matrix.png](instruction_conditioning/confusion_matrix.png) · [representative_triplet.png](instruction_conditioning/representative_triplet.png)

## Part5

[Results by exact instruction](part5/per_instruction_results.md)

Scored 90/90 episodes. [Suite report](part5/summary.md) · [Episode JSON](part5/episodes.json)

| Group | Episodes | Grasp | Correct approach | Approach ≤5 mm | Approach ≤2 mm | Wrong approach | Official success | Wrong-hole insertion | Δ grasp (pp) | Δ correct approach (pp) | Δ official success (pp) | Δ wrong-hole insertion (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 15 | 15/15 (100.0%) | 15/15 (100.0%) | 12/15 (80.0%) | 11/15 (73.3%) | 2/15 (13.3%) | 0/15 (0.0%) | 0/15 (0.0%) | +0.0 | +0.0 | +0.0 | +0.0 |
| reworded | 15 | 15/15 (100.0%) | 15/15 (100.0%) | 10/15 (66.7%) | 7/15 (46.7%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | +0.0 | +0.0 | +0.0 | +0.0 |
| changed_word_order | 15 | 15/15 (100.0%) | 6/15 (40.0%) | 2/15 (13.3%) | 0/15 (0.0%) | 2/15 (13.3%) | 0/15 (0.0%) | 0/15 (0.0%) | +0.0 | -60.0 | +0.0 | +0.0 |
| synonyms | 15 | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | -100.0 | -100.0 | +0.0 | +0.0 |
| short_instruction | 15 | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | -100.0 | -100.0 | +0.0 | +0.0 |
| conversational | 15 | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | -100.0 | -100.0 | +0.0 | +0.0 |

[confusion_changed_word_order.png](part5/confusion_changed_word_order.png) · [confusion_conversational.png](part5/confusion_conversational.png) · [confusion_nominal.png](part5/confusion_nominal.png) · [confusion_reworded.png](part5/confusion_reworded.png) · [confusion_short_instruction.png](part5/confusion_short_instruction.png) · [confusion_synonyms.png](part5/confusion_synonyms.png) · [language_generalization.png](part5/language_generalization.png)

## Reproduce

```powershell
output/part3/venv/Scripts/python.exe -B -m src.stress_testing.run_submission_evaluations --checkpoint models/smolvla-00109477
```

Start with a fresh output directory when running against the packaged checkpoint. Use the same command to resume that run and skip journaled episodes. Add `--retry-errors` to archive and rerun execution errors.
