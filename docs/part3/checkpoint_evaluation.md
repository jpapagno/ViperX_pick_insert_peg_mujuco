# Intermediate checkpoint evaluation

The initial comparison uses five held-out peg placements for each of the three named holes. All other scene settings are nominal. The peg starts within ±0.25 mm of its nominal X/Y center to distinguish these scenes from the existing nominal demonstrations. The same placement seeds, task strings and policy noise seeds are reused for every checkpoint and horizon. Seeds 73021001–73021005 are reserved for this validation suite. Keep them out of Part 4's official test set. The runner checks seeds and exact peg offsets against Part 2 attempts.

The VLA receives only the canonical instruction, joint state and two RGB views. Queued actions use LeRobot's existing action queue. Timing starts after camera rendering and includes policy preprocessing, prediction and the synchronized CPU action return. Chunk and queued latencies have separate means and P95s. Full rollout success follows the shared scorer and the 20 mm target insertion, 15 N whole-episode peak, wrong-hole and 30-second rules. A force-limit breach ends the rollout as in the demonstrator. Successful insertions continue to the time limit so later force or wrong-hole violations count.

- Grasp follows the demonstrator's lift criterion. The peg tip must reach 45 mm above the table.
- Slip is displacement greater than 2 mm from the peg's TCP-frame position at first lift, before the peg enters any hole. Drop follows the shared scorer: the tip returns below 4 mm after lift and before any hole reaches 20 mm depth.
- Alignment requires the lifted tip to be within the target's radial clearance, no more than 15 mm above the opening, with the peg axis within 5° of upright.
- Insertion success is reaching 20 mm in the named hole, measured independently of force compliance. Target final and maximum depth use the shared scorer's entry footprint with a 2 mm minimum entry. Failure stage is the first unreached stage, with explicit wrong-hole and post-insertion force categories.
- The first example of each observed success outcome per hole is recorded in an annotated front-camera video. Episodes are journaled independently. If an unfinished episode is interrupted, rerunning starts that episode from the same seed. Selected interrupted video renders can be recovered from a compact pose trace.

Checkpoint loss uses the nearest logged training metric at or before the save step. Learning rate comes from the exact scheduler checkpoint. Checkpoint GPU-hours are approximate to the 10-second ledger heartbeat and exclude benchmarking and prior evaluations. Evaluation leases, including model load and checkpoint-group teardown, are accounted for in the same Part 3 ledger. The evaluation directory contains a mirror of that ledger.

## Run from PowerShell

```powershell
$py = 'output/part3/venv/Scripts/python.exe'
& $py -m src.vla_fine_tuning.evaluate_checkpoints --checkpoint 00011925 --checkpoint 00024898 --pause-training --detach
& $py -m src.vla_fine_tuning.evaluate_checkpoints --checkpoint output/part3/training/checkpoints/00024898 --detach
& $py -m src.vla_fine_tuning.evaluate_checkpoints --all --detach
& $py -m src.vla_fine_tuning.evaluate_checkpoints --latest --horizon 5 --episodes 3 --detach
& $py -m src.vla_fine_tuning.evaluate_checkpoints --report
```

Use `--pause-training` to request a graceful checkpointed pause and automatic resume after evaluation. With training active, commands without that flag stop before allocated GPU work. Horizons 50, 25, 10, 5 and 1 are supported. `--episodes` counts episodes per hole. `--rerun` replaces the selected episode results. The initial cumulative evaluation allowance is 900 GPU-seconds. For future evaluations, `--gpu-budget-seconds` explicitly sets a new cumulative allowance, still subject to the shared assignment limit and Part 4 reserve. GPU allocation stays sequential with training.
