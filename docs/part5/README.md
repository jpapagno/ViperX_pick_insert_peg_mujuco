# Part 5 · Language generalization

[language_trials.yaml](language_trials.yaml) contains 27 instructions, with three phrasings per hole in each tier.

| Tier | Wording | Example for the middle hole |
| --- | --- | --- |
| In-domain | Exact Part 2 training wording | Insert the peg into the middle hole. |
| Out-of-domain | Unseen direct requests with synonyms, reordered clauses, and a question | The hole at the center is where the peg should go. |
| Really out-of-domain | Unseen instructions that identify the hole by counting or exclusion | Leave the left and right openings empty. Seat the round pin in the only opening remaining. |

All instructions ask for the same peg insertion. Each seed uses identical scene settings across all 27 prompts, with nominal physics and visuals and ±0.25 mm peg-start jitter on each axis. Each rollout resets the simulator and policy and receives only the instruction string as its task input. The two held-out tiers have zero exact-string overlap with the Part 2 fine-tuning dataset. Part 2 used three wordings per hole as language augmentation.

## Run later

Use one fixed checkpoint and execution horizon for the entire comparison. From the repo root, `--episodes 2` gives 54 trials, 18 per tier and six per hole within each tier.

```powershell
$py = 'output/part3/venv/Scripts/python.exe'
& $py src/evaluate.py --variations docs/part5/language_trials.yaml --episodes 2 --policy final --output output/part5/final
& $py -X utf8 -m src.language_generalization.report_language output/part5/final
```

`--policy final` uses the pipeline's selected policy. To evaluate a specific VLA checkpoint, use `--policy vla --checkpoint <path>` and a separate output directory. Use `--resume` with the original options and checkpoint to continue an interrupted rollout.

The report gives overall and per-hole rates and percentage-point changes from in-domain wording. It includes a scene and target only when all nine prompts for that pair have completed without execution errors. Success uses the assignment scorer. Wrong-hole rate counts any non-target insertion to at least 20 mm, including episodes that also exceeded the force limit. Raw per-trial records preserve the instruction, requested hole, entered hole, and outcome.
