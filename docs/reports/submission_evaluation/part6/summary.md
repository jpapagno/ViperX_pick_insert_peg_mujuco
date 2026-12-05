# Part6

Scored 280/280 episodes. Remaining 0. Execution errors in the current journal 0.
Rate denominators use scored episodes. Wording deltas pair each category with nominal by seed and target.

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

The actuator comparison uses the repository's original and locally tuned simulator controllers. Real-arm Part 7 calibration evidence is unavailable.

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


## Representative failures

- Nominal · alignment_failure · [00-0000 trace](examples/00-0000.npz)
- Nominal · insertion_failure · [00-0001 trace](examples/00-0001.npz)
- Nominal · excessive_contact_force · [00-0013 trace](examples/00-0013.npz)
- Clearance · insertion_failure · [01-0000 trace](examples/01-0000.npz)
- Clearance · alignment_failure · [01-0001 trace](examples/01-0001.npz)
- Clearance · excessive_contact_force · [01-0005 trace](examples/01-0005.npz)
- Friction · insertion_failure · [02-0000 trace](examples/02-0000.npz)
- Friction · excessive_contact_force · [02-0005 trace](examples/02-0005.npz)
- Friction · alignment_failure · [02-0008 trace](examples/02-0008.npz)
- Mass · insertion_failure · [03-0000 trace](examples/03-0000.npz)
- Mass · excessive_contact_force · [03-0001 trace](examples/03-0001.npz)
- Mass · alignment_failure · [03-0010 trace](examples/03-0010.npz)
- Peg start · alignment_failure · [04-0000 trace](examples/04-0000.npz)
- Peg start · transportation_drop · [04-0003 trace](examples/04-0003.npz)
- Peg start · excessive_contact_force · [04-0004 trace](examples/04-0004.npz)
- Peg start · transportation_failure · [04-0005 trace](examples/04-0005.npz)
- Peg start · insertion_failure · [04-0009 trace](examples/04-0009.npz)
- Peg start · wrong_hole_approach · [04-0014 trace](examples/04-0014.npz)
- Fixture pose · alignment_failure · [05-0000 trace](examples/05-0000.npz)
- Fixture pose · insertion_failure · [05-0001 trace](examples/05-0001.npz)
- Fixture pose · transportation_failure · [05-0003 trace](examples/05-0003.npz)
- Fixture pose · wrong_hole_approach · [05-0004 trace](examples/05-0004.npz)
- Fixture pose · excessive_contact_force · [05-0009 trace](examples/05-0009.npz)
- Latency · alignment_failure · [06-0000 trace](examples/06-0000.npz)
- Latency · excessive_contact_force · [06-0001 trace](examples/06-0001.npz)
- Latency · insertion_failure · [06-0002 trace](examples/06-0002.npz)
- Lighting · insertion_failure · [08-0001 trace](examples/08-0001.npz)
- Lighting · alignment_failure · [08-0002 trace](examples/08-0002.npz)
- Textures · insertion_failure · [09-0000 trace](examples/09-0000.npz)
- Textures · alignment_failure · [09-0001 trace](examples/09-0001.npz)
- Camera pose · insertion_failure · [10-0000 trace](examples/10-0000.npz)
- Camera pose · excessive_contact_force · [10-0003 trace](examples/10-0003.npz)
- Camera pose · alignment_failure · [10-0006 trace](examples/10-0006.npz)
- Camera pose · grasp_failure · [10-0016 trace](examples/10-0016.npz)
- Distractors · insertion_failure · [11-0000 trace](examples/11-0000.npz)
- Distractors · alignment_failure · [11-0001 trace](examples/11-0001.npz)
- Distractors · grasp_failure · [11-0009 trace](examples/11-0009.npz)
- Distractors · excessive_contact_force · [11-0016 trace](examples/11-0016.npz)
- Combined · transportation_failure · [12-0000 trace](examples/12-0000.npz)
- Combined · alignment_failure · [12-0001 trace](examples/12-0001.npz)
- Combined · excessive_contact_force · [12-0003 trace](examples/12-0003.npz)
- Combined · transportation_drop · [12-0007 trace](examples/12-0007.npz)
- Combined · grasp_failure · [12-0008 trace](examples/12-0008.npz)
- Original actuators · grasp_failure · [original-0000 trace](examples/original-0000.npz)
- Original actuators · transportation_drop · [original-0001 trace](examples/original-0001.npz)
