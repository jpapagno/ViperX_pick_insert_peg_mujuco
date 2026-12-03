# Robot calibration

This report covers gripper gain, grasp depth, and peg retention in MuJoCo.

## How we tuned the gripper

The Menagerie model shipped with a gripper position gain of **300**. We first raised it to **9740** using a pre-positioned peg in a bench test. That setup produced about 12 N per jaw, but the subsequent pickup test measured **12.736 N left and 9.028 N right** (10.882 N per jaw on average) and the peg slipped. The pickup test reproduced that result across ten nominal trials.

At the original grasp depth, an in-memory gain of **13849.0625** brought both jaw averages to **12.003 N**, but peak slip was still **51.673 mm**. Moving the grasp 5 mm lower at that same gain reduced slip to **0.079 mm**, with **11.63 N** on each jaw. We then tuned the gain at the lower grasp: **14290** produced **11.873 N per jaw**, **14517** produced **11.997 N**, and **14550** produced **12.015 N**. We saved **14550** as the production gain and reproduced the measurement from the saved MJCF.

## Experiment results

Grasp depth is the commanded TCP distance below the top of the 50 mm peg. The production grasp is 20 mm below the top, targeting 30 mm of exposed peg. Peg–finger friction stayed at 0.8.

| Gain | Grasp depth | Left jaw mean | Right jaw mean | Peak slip under 15 N |
| ---: | ---: | ---: | ---: | ---: |
| 14550 | 15 mm | 12.533 N | 12.533 N | 55.964 mm |
| **14550** | **20 mm** | **12.015 N** | **12.015 N** | **0.067 mm** |

At the same gain, the original pickup slipped **55.964 mm**, while the lower pickup slipped **0.067 mm** and passed the 1 mm retention limit. Raising the gain at the original pickup produced higher jaw force but did not resolve retention. The same-gain comparison uses one recorded nominal trial per pickup depth.

- Original pickup, 15 mm: [video](../figures/gripper-validation-original.mp4), [force chart](../figures/gripper-axial-load.png), [slip chart](../figures/grasp-slip-original.png), [CSV](gripper-trial-original.csv).
- Lower pickup, 20 mm: [video](../figures/gripper-validation-lower.mp4), [force chart](../figures/gripper-axial-load.png), [slip chart](../figures/grasp-slip.png), [CSV](gripper-trial-lower.csv).

## Measurement and replay

The validator picks up the standing peg, lifts it in free space, and holds it for 1 s. Each jaw value is the mean of its summed peg-contact normal forces over the final 0.20 s of settling, before the push. We interpret 12 N as a per-jaw target and use a 0.25 N tolerance in the validator. The TCP midpoint offset is reported as a measurement.

The validator applies 15 N along the peg's local axis at every physics step for 2 s. It reports the maximum displacement of the peg in the TCP frame during that interval, followed by displacement after 1 s of recovery. The force charts show the external axial load. The jaw forces are the pre-push measurements in the table.

With the Docker container running, replay both conditions:

```powershell
docker exec mujoco_sim python3 -m src.calibration.validate_gripper --headless --grasp-depth-mm 15 --plots --video --output /tmp/gripper-original
docker exec mujoco_sim python3 -m src.calibration.validate_gripper --headless --grasp-depth-mm 20 --plots --video --output /tmp/gripper-lower
```

The original-pickup run exits with status 1 because it fails validation. It still writes the recording and charts.
