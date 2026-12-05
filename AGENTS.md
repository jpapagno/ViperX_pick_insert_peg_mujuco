# AGENTS.md

## Project Overview

This repository contains a Robotics Simulation Engineer take-home assignment for language-conditioned peg insertion using a ViperX 300S robot.

The project uses:

- MuJoCo for simulation.
- A scripted feedback-based demonstrator.
- LeRobot for demonstration storage and policy training.
- SmolVLA for language-conditioned manipulation.
- Residual reinforcement learning for investigating precision insertion.
- Automated evaluation under physical, visual and language variations.

The assignment requirements PDF is the primary source of truth.

## General Instructions

- Minimize token and credit consumption.
- Inspect existing implementations before creating new ones.
- Reuse existing scripts, utilities, configurations and experimental results wherever possible.
- Keep implementations simple, modular and reproducible.
- Avoid unnecessary abstractions, dependencies and repository restructuring.
- Do not change unrelated files.
- Do not repeatedly read large logs or generated datasets when summaries are sufficient.
- Prefer automated scripts over repeated agent-driven execution.
- Make reasonable implementation decisions autonomously unless they materially affect the project's requirements or results.

## Current Project Phase

The project is in its final submission and documentation phase.

Prioritize:

1. Completing and collecting evaluation results.
2. Finalizing documentation.
3. Generating the submission video.
4. Verifying submission interfaces and reproducibility.
5. Cleaning up repository organization.

Do not begin new research directions or extensive optimization unless explicitly requested.

## Protect Existing Work

- Do not interrupt active training or evaluation processes.
- Do not overwrite existing checkpoints, datasets, experimental results or agent logs.
- Do not modify validated simulation parameters without a clear justification.
- Preserve the production demonstrator and existing policy implementations.
- Do not regenerate existing experimental evidence if compatible results already exist.
- Preserve original experimental artifacts, including unsuccessful experiments.
- Do not launch GPU training without explicit authorization.

The assigned training budget is 12 GPU-hours. The recorded training consumption has already exceeded this limit. Report the actual usage transparently.

## Simulation and Evaluation

The task is to grasp a peg, transport it to the hole specified by a language instruction, and insert it while respecting the assignment's contact-force constraint.

Important implementation details:

- Physics timestep: 2 ms.
- Control frequency: 50 Hz in simulation time.
- Ten physics substeps per control interval.
- Seven-dimensional action space.
- Front and wrist RGB camera observations.
- Official insertion depth requirement: at least 20 mm.
- Maximum permitted peak peg–fixture contact force: 15 N.
- Episode duration limit: 30 seconds.

Preserve the official assignment success criteria.

Additional diagnostic metrics may include:

- Grasp retention.
- Correct-hole approach.
- Approach within 5 mm.
- Approach within 2 mm.
- Shallow entry of at least 2 mm.
- Wrong-hole approach.
- Wrong-hole insertion.
- Peak contact force.

Do not confuse diagnostic success with official insertion success.

Correct-hole approach must be evaluated using actual episode-specific hole positions and a grasped peg.

Privileged simulation state may be used for evaluation and clearly labeled diagnostic experiments, but must not be introduced into the deployed learned policy unless explicitly permitted by the assignment.

## Model and Training

The selected SmolVLA configuration is:

- Checkpoint: 109,477 optimizer steps.
- Prediction chunk: 50 actions.
- Execution horizon: 5 actions.
- Frozen vision-language backbone.
- Fine-tuned action expert and projections.
- Seven-dimensional state and action adaptation.

Verify these values against the actual checkpoint configuration before using them.

The demonstration dataset contains 300 successful episodes, balanced across the three holes.

Do not change the selected checkpoint or inference configuration when comparing evaluation results unless the experiment explicitly requires it.

The residual RL experiments did not produce a sustained improvement in compliant insertion. Preserve this finding rather than selectively reporting the best checkpoint as the final result.

Oracle controllers are diagnostic experiments, not deployable learned policies.

## Experimental Results

Existing experimental outputs are the authoritative source for numerical results.

When reporting results:

- Include episode counts alongside percentages.
- Identify the checkpoint, execution horizon and evaluation configuration.
- Distinguish completed evaluations from partial or ongoing evaluations.
- Preserve unsuccessful results and limitations.
- Do not combine incompatible evaluation cohorts.
- Do not fabricate missing metrics.
- Do not silently change metric definitions.
- Distinguish measured results from proposed improvements.

The technical report contains an interim evaluation snapshot. Check for newer compatible results before updating submission documentation.

Where possible, generate tables and figures directly from recorded experimental outputs rather than manually copying values.

## Documentation

Maintain the following primary submission documents:

- `README.md`: Concise project overview, results, setup and reproduction instructions.
- `ENGINEERING_DECISIONS.md`: First-person chronological engineering notes and reflections.
- Technical report PDF: Maximum three pages.
- Submission video: Maximum two minutes.

The engineering decisions document should preserve the author's personal language, thought process, mistakes and changes in direction. Do not rewrite it into an excessively formal or lengthy research paper.

Avoid duplicating large amounts of content across documentation files.

Use relative repository paths for images, diagrams, videos and supporting results.

Verify that referenced files exist before finalizing documentation.

Clearly disclose:

- Incomplete experiments.
- Unverified real-arm calibration.
- Inference throughput limitations.
- Unverified deployment on a physical 8 GB GPU.
- Training budget overrun.
- Limitations of simulation fidelity.

## Repository Organization

Keep the repository easy to navigate without unnecessarily disrupting working code.

- Keep required submission entry points accessible from the repository root.
- Group documentation, configurations, scripts, figures and experimental results logically.
- Preserve existing source paths where moving files would introduce unnecessary risk.
- Update relative links and path references when moving files.
- Avoid duplicate artifacts.
- Exclude caches, temporary files, credentials and unnecessary large generated files from Git.
- Provide model weights or reproducible download instructions.
- Preserve required AI agent logs.

Do not perform destructive cleanup or delete experimental evidence without explicit permission.

## Submission Requirements

Verify the assignment's required interfaces:

### Policy

`policy.py`

Expose a `Policy` class with:

- `reset()`
- `act(obs)`

The action must contain seven floats in the required format.

### Evaluation

`evaluate.py --variations <yaml> --episodes N --policy P`

Support the required policy selections:

- `demonstrator`
- `vla`
- `final`

Preserve the assignment-defined JSON output fields and camera-frame requirements.

### Calibration

`calibrate.py --episodes <list>`

Report actual calibration capabilities and limitations. Do not represent incomplete calibration as completed.

### Environment

- Provide a Dockerfile with GPU support.
- Include contact, randomization and actuator settings in `sim_params.yaml`.
- Document dependencies and reproduction commands.
- Include model weights or a download mechanism.

Consult the assignment PDF for exact interface requirements.

## Testing and Validation

Before completing a task:

1. Run the smallest relevant validation.
2. Check for broken imports, paths and configuration references.
3. Verify that generated results match their source data.
4. Check that required interfaces remain functional.
5. Inspect generated visual artifacts where applicable.

Avoid expensive full evaluations when a smoke test is sufficient.

Do not claim that something has been tested unless it was actually tested.

## Task Completion

Keep final responses concise.

Report:

- What changed.
- Relevant file paths.
- Validation performed.
- Results obtained.
- Remaining limitations or blockers.

Do not provide lengthy explanations of routine implementation details unless requested.

For long-running experiments, prefer self-contained scripts that automatically save results, logs and summaries without requiring repeated agent intervention.

The goal is a technically honest, reproducible and well-organized submission that demonstrates engineering judgment rather than artificially maximizing reported success rates.