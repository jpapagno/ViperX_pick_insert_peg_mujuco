# Engineering Decisions and Development Notes

This document follows my thought process throughout the project, including the engineering decisions I made, experiments I ran, things that worked, and things I would approach differently given more time.

## Part 1 — Simulation and Demonstrator

### MuJoCo over Isaac Lab

I chose MuJoCo for a few reasons:

- Computational efficiency was important given the limited GPU budget.
- Photorealistic rendering was not required for this project. While Isaac Lab offers greater visual realism, I didn't think the additional complexity was necessary here.
- The arm asset was already provided as a MuJoCo MJCF model. This reduced setup time and eliminated the additional work of converting the asset to USD and validating its kinematics.

I downloaded the ViperX asset from the following [MuJoCo Menagerie commit](https://github.com/google-deepmind/mujoco_menagerie/commit/79a68d43c43bf2a2b281495be4c0fe7759506db2).

### Collision representation

I chose to represent the fixture's hole walls using convex mesh prisms arranged around the outside of each hole. This gives us an empty circular interior for peg insertion while avoiding the problems associated with representing a concave collision object as a single convex mesh.

We can use more or fewer facets to represent each hole:

- More facets → greater geometric accuracy and potentially more collision computation.
- Fewer facets → simpler collision geometry but greater radial error.

![Collision geometry approximation](../figures/collision-geometry-approximation.png)

I went with 64 tangent facets per hole as a baseline, giving a calculated maximum radial error of approximately 0.012–0.013 mm, depending on the hole.

The actual implementation uses 68 convex mesh pieces per hole because some segments are split at the rectangular fixture boundaries.

This is something I would revisit if collision computation became a bottleneck or if greater geometric accuracy was required. I did not run a throughput benchmark across different facet counts.

[Collision geometry visualization](../figures/collision-geometry-visualization.mp4)

### Timestep and solver

I chose a 2 ms physics timestep with a 50 Hz control frequency, giving us ten physics substeps for each action.

| Parameter | Value |
|---|---|
| Physics timestep | 2 ms |
| Control timestep | 20 ms |
| Physics substeps per action | 10 |
| Solver | Newton |
| Maximum solver iterations | 100 |
| Solver tolerance | 1e-9 |

Given how small the insertion clearances are, I wanted to start with a relatively conservative timestep and solver configuration to better resolve contact dynamics.

I measure contact force at every physics substep using MuJoCo's `mj_contactForce`, summing the normal forces between the peg and fixture. The maximum of these measurements is used for the 15 N force limit.

A timestep and solver convergence study would be useful to determine whether these settings could be relaxed without affecting insertion behavior.

### TCP and cameras

I configured the TCP at the midpoint of the fingertips when holding a 20 mm object.

Both cameras follow the assignment specifications.

| Camera | Resolution | Horizontal FOV |
|---|---|---|
| Wrist | 640 × 480 RGB | 90° |
| Front | 640 × 480 RGB | 70° |

The front camera provides global context, while the wrist camera provides a closer view of the peg and fixture during manipulation.

Rendering uses GPU EGL.

### Friction and contact parameters

I used geom priorities to achieve the prescribed sliding friction coefficients.

| Contact pair | Sliding friction |
|---|---:|
| Peg–fixture | 0.5 |
| Peg–finger | 0.8 |
| Peg–table | 0.4 |

I used `condim=3` for most task contacts, since normal and sliding friction are the primary contact behaviors required.

For the gripper pads, I retained `condim=4` from the original arm model, which also allows torsional friction.

The original Menagerie finger-pad impedance parameters (`solimp="2 1 0.01"`) looked unusual, but I decided to leave them alone for the baseline rather than change several contact parameters simultaneously.

This is something I would investigate further through physical contact validation.

### Gripper gain and grasp stability

The original gripper proportional gain was 300, which was not enough to produce the required gripping force.

I initially tried a gain of 9,740, which produced forces in the approximate range of 9–12 N. Increasing the gain to 14,550 brought the measured gripping force closer to the requirement.

However, getting the correct gripping force did not necessarily mean the peg was stable in the gripper.

The assignment requires the held peg to move less than 1 mm under a 15 N axial load applied for two seconds. The original grasp location failed this test even after increasing the gain.

Instead of increasing the gain further, I experimented with moving the grasp location 5 mm lower.

| Parameter | Original grasp | Modified grasp |
|---|---:|---:|
| Grasp depth | 15 mm | 20 mm |
| Proportional gain | 14,550 | 14,550 |
| Mean force per jaw | 12.533 N | 12.015 N |
| Maximum peg displacement | 55.964 mm | 0.067 mm |

The modified grasp passed the retention test.

This was interesting because I originally thought the problem was primarily the actuator gain, but grasp geometry ended up making a much larger difference.

### Demonstrator development

After getting the IK controller set up, I was having trouble with the arm not being particularly stable. When it attempted to insert the peg, it frequently exceeded the 15 N force limit.

I had Codex run an evaluation loop to improve the demonstrator, making changes to the controller based on the failures it observed.

This eventually produced a reliable demonstrator that I used to generate the training episodes.

### Demonstrator ablation study

After reading the requirements more carefully, I realized that my demonstrator's success rate was much higher than what the assignment suggested we should expect from the prescribed baseline.

The evaluation loop I had Codex run had made the demonstrator more complex, including adjustments based on the actual position and orientation of the grasped peg.

This was something I had overlooked while trying to get the demonstrator working, and I only really revisited it after generating the episodes.

To figure out how overengineered the demonstrator actually was, I had Codex conduct a cumulative ablation study, adding each modification back to the original prescribed controller.

See the [ablation study prompt](../prompts/demonstrator-ablation.txt). The results and figure are below.

| Variant | Modification | Success |
|---|---|---:|
| V0 | Prescribed baseline | 0% |
| V1 | Dynamic bias compensation | 0% |
| V2 | Grasp stability | 30% |
| V3 | Force guard | 28.3% |
| V4 | Reduced movement speeds | 25% |
| V5 | Dynamic peg-to-TCP transform | 0% |
| V6 | Cartesian PI feedback | 60% |
| V7 | Orientation feedback | 70% |
| V8 | Extended settling | 100% |

Each variant was evaluated on 60 matched randomized-physics episodes.

![Demonstrator ablation results](../figures/demonstrator-ablation.png)

It seems like several of the engineering changes I made were actually necessary for the resulting controller's performance.

Cartesian position feedback improved insertion success, but also introduced excessive contact forces. Orientation feedback reduced those forces, and increasing the settling time from 0.3 to 1.5 seconds resolved the remaining failures in the evaluated cohort.

The result was a controller that achieved 60/60 successful, force-compliant insertions across all three holes and provided a reliable way to generate demonstrations.

One thing I would do differently is conduct these ablations during controller development rather than retrospectively. The cumulative study also doesn't prove that every modification is individually necessary.

---

## Part 2 — Demonstration Generation

Given the 12-hour training budget, I chose to start with 300 successful demonstrations and relatively small domain randomization ranges.

I wanted to expose the model to diverse conditions without making the initial learning problem unnecessarily difficult. The initial randomization ranges and instructions are documented in the [Part 2 dataset notes](../part2/dataset-generation.md) and [generation prompt](../prompts/dataset-generation.txt).

### Dataset decisions

- **Failed examples:** I chose not to include failed or over-force demonstrations. Standard SmolVLA imitation training does not inherently distinguish failed behavior from desirable behavior. Including these actions could teach the model to reproduce them.
- **Matched scenes:** I wanted identical initial scenes to lead to three different destinations depending on the instruction. We ended up with 97 complete left/middle/right triplets, which should help teach language conditioning.
- **Recovery examples:** Twelve successful demonstrations used spiral recovery. This gives the model some exposure to contact-rich recovery, although 4% of the dataset may not be enough to learn this behavior reliably.
- **Compression:** Approximately 495 GB of estimated uncompressed RGB data was stored in a dataset occupying only 2.61 GB. The reported image reconstruction errors were small.
- **Selection bias:** Only four episodes were rejected. Given this low rejection rate, I was less concerned about introducing significant selection bias, although filtering still favors successful behavior.

### Dataset statistics

| Metric | Result |
|---|---:|
| Attempted demonstrations | 304 |
| Accepted demonstrations | 300 |
| Left / Middle / Right | 100 / 100 / 100 |
| Rejected demonstrations | 4 |
| Complete matched triplets | 97 |
| Spiral recovery demonstrations | 12 |
| Recorded timesteps | 268,551 |
| Stored dataset size | 2.61 GB |

### Domain randomization

| Category | Dataset proportion |
|---|---:|
| Nominal | 10% |
| Physics only | 20% |
| Visual only | 20% |
| Combined | 50% |

Physics randomization includes friction, peg mass, peg starting position, fixture pose and actuator parameters.

Visual randomization includes lighting, textures, camera pose and distractors.

The exact configured ranges are documented in the Part 2 configurations.

Most of Part 2 was implemented by Codex from a single detailed prompt, taking approximately 20 minutes. See the [Part 2 generation prompt](../prompts/dataset-generation.txt).

Dataset output: `output/part2/training/dataset`

### Randomization verification

One gap is the verification of the randomization.

Although the physical and visual parameters are changed in the simulation, I did not independently verify the physical effect of every randomized parameter through controlled experiments.

For example, changing the peg mass in the simulator should affect its dynamics, but I did not run a controlled A/B experiment to validate that behavior. Other changes, such as peg starting position and visual appearance, are easier to verify directly.

See the physics randomization test documentation:

[Physics randomization tests](../figures/physics-randomization-tests.png)

This is something I would spend more time validating before using the simulator for a larger training project.

---

## Part 3 — SmolVLA Training

I chose to train on the 300 demonstrations I collected, with the intention of leaving some GPU hours available for improving insertion through a residual policy later on.

### Adapting SmolVLA

The main changes needed to adapt the pretrained model to this robot were:

1. Adapt the seven-dimensional observation state and action space to SmolVLA's 32-dimensional representation by padding the remaining values with zeros.
2. Normalize the values using statistics from the training demonstrations.
3. Adapt the camera inputs. The pretrained model supports three camera inputs, while this task uses two. Adapt the image preprocessing to the model's expected input.
4. Determine the action chunk size. Since the pretrained model uses a prediction chunk of 50 actions, I decided to retain that initially and experiment with different execution horizons during evaluation without consuming additional training hours.

![Policy architecture](../figures/policy-architecture.png)

### Fine-tuning strategy

I considered several options:

| Strategy | Trainable components | Relative cost |
|---|---|---|
| Full fine-tuning | Entire model | High |
| Action expert fine-tuning | Action expert and projections | Medium |
| LoRA | Low-rank parameter updates | Low |
| Output projection only | Final action projection | Very low |

I went with action expert fine-tuning to get the most out of the 300 demonstrations without using the entire allocated training budget.

The idea was to retain the visual and language representations of the pretrained model while adapting its motion generation to the ViperX.

![Action expert fine-tuning](../figures/action-expert-fine-tuning.png)

If this approach could not fit within the VRAM constraint or was too slow, LoRA would have been my fallback.

### Training configuration

| Parameter | Value |
|---|---|
| Precision | BF16 |
| Optimizer | AdamW |
| Effective batch size | 4 |
| Peak learning rate | 1e-4 |
| Warmup | 500 steps |
| Prediction chunk | 50 actions |
| Denoising steps | 10 |
| Frozen parameters | Approximately 350.2M |
| Trainable parameters | Approximately 99.9M |

### Training notes

The earlier evaluation results were promising, so I opted to continue training.

Around four hours into training, the model was getting quite good at grasping the peg, but I was not seeing the insertion results I wanted.

| Optimizer steps | Execution horizon | Grasp retention | Compliant insertion |
|---:|---:|---:|---:|
| 11,925 | 10 | 3/15 | 0/15 |
| 24,898 | 10 | 7/8* | 0/8 |
| 109,477 | 10 | 14/15 | 0/15 |
| 109,477 | 5 | 15/15 | 0/15 |

*The intermediate evaluation was incomplete.*

The median eligible peg tilt was also around eight degrees at horizon 10. Given the size of the insertion clearances, this makes insertion particularly difficult.

This made me want to pivot toward experimenting with action chunking and a residual RL policy to improve fine-grained control.

### Action chunking

One nice thing about SmolVLA's action chunking is that we can change how many predicted actions we execute before replanning, without retraining the model.

I experimented with reducing the execution horizon from 10 to 5.

| Metric | h = 10 | h = 5 |
|---|---:|---:|
| Grasp retention | 14/15 | 15/15 |
| Median eligible peg tilt | 8.15° | 6.44° |
| Median eligible lateral error | 0.71 mm | 1.69 mm |
| Compliant insertion | 0/15 | 0/15 |

Although the shorter horizon improved some metrics, it did not improve everything.

I selected checkpoint `00109477` with an execution horizon of 5 for downstream evaluation.

The selected checkpoint corresponds to 4.44 GPU-hours of training. The cumulative VLA training ledger records 5.67 GPU-hours across all runs.

### Inference performance

The environment operates at 50 Hz in simulation time, but the VLA did not achieve sustained real-time 50 Hz inference.

At horizon 5, synchronous execution achieved approximately 0.443× real time.

A more efficient inference pipeline, potentially including asynchronous inference and overlapping action generation with execution, would be worth investigating.

---

## Part 4 — Residual RL

### Initial approach

It is interesting that we are trying to teach one policy to complete this entire task rather than breaking it into separate grasping, transportation and insertion policies.

The residual RL approach seemed like a good way to retain the VLA's learned capabilities while improving the fine-grained control required for insertion.

The intended residual correction was limited to ±0.03 radians per arm joint, with the VLA's gripper command remaining unchanged.

### First RL experiment

About two hours into residual RL training, the evaluation showed that it was actually regressing the success of the overall policy.

The residual was active throughout the task, including grasping and transportation, and was interfering with behavior that the VLA had already learned.

This was an oversight on my part. I thought the residual was only being applied during insertion, but I was moving too quickly and had not verified the implementation carefully enough.

I decided to restart training with the residual restricted to the insertion phase.

![Residual policy activation](../figures/insertion-gate.png)

### Restricting RL to insertion

The idea was to let the VLA handle the parts of the task it was already good at, while using the residual to improve alignment and insertion.

The VLA would remain active throughout the episode, rather than handing control over to a separate scripted controller.

![Insertion-only residual policy](../figures/insertion-only-residual.png)

I also experimented with isolating the insertion problem during training by starting from states where the peg was already grasped. This was intended to reduce the time spent repeatedly performing the earlier stages of the task.

### Simplifying the reward

I started seeing some shallow entry into the holes, but still very little full insertion.

It turned out that the RL reward was still largely designed around the entire task rather than specifically around alignment and insertion.

This was another gap in the implementation. I decided to simplify the reward so that the residual could focus more directly on the behavior I wanted it to learn.

![Simplifying the RL reward](../figures/residual-reward-simplification.png)

### RL results

| Policy | Grasp retention | Compliant insertion |
|---|---:|---:|
| Frozen VLA | 15/15 | 0/15 |
| Ungated residual | 0/15 | 0/15 |
| Best observed gated residual | 15/15 | 2/15 |
| Later gated residual | 15/15 | 0/15 |

I ran the RL policy overnight, and unfortunately the results were not what I was hoping for.

The gated approach restored grasp retention and showed occasional insertion success, but that improvement was not sustained.

At this point, I was frustrated because I had spent a significant portion of the training budget without obtaining a reliable improvement over the VLA.

### Investigating the problem

I wanted to take a similar approach to the demonstrator ablation study: isolate ideas and run smaller experiments to figure out what was actually preventing insertion.

One question was whether the ±0.03 rad residual correction limit was sufficient to correct the errors produced by the VLA in the first place.

I investigated this using privileged oracle controllers.

| Controller | Compliant insertion |
|---|---:|
| Frozen VLA | 0/15 |
| Best observed learned residual | 2/15 |
| Bounded Jacobian oracle | 1/15 |
| Bounded demonstrator-based oracle | 13/15 |

The demonstrator-based oracle results suggest that the correction bound itself is not necessarily the fundamental limitation.

However, these oracle experiments use privileged simulation information and are diagnostic experiments, not valid final learned policies.

I would like to spend more time investigating how to teach a residual policy to produce similar corrections using only the permitted observations.

---

## Parts 5 and 6 — Switching to Diagnostic Evaluation

At this point, I decided to switch gears and focus on getting a better understanding of what the VLA had actually learned.

Since the model was not reliably inserting the peg, evaluating everything solely through the official insertion success metric was not very informative.

I moved toward a tiered evaluation strategy that separates the different capabilities required to complete the task.

![Tiered evaluation](../figures/tiered-evaluation.png)

The idea is to measure:

- Whether the model successfully grasps the peg.
- Whether it transports the peg to the correct hole.
- How closely it approaches the correct hole.
- Whether it achieves shallow entry.
- Whether it completes the official insertion task within the force limit.

I still report the official assignment success metric. The additional metrics are intended to help understand where the policy is failing, not redefine success.

### Current VLA evaluation results

At the time of writing, 84 episodes of the larger evaluation had completed.

| Metric | Result |
|---|---:|
| Correct approach within 5 mm | 82/84 (97.6%) |
| Correct approach within 2 mm | 67/84 (79.8%) |
| Target entry of at least 2 mm | 19/84 (22.6%) |
| Official insertion success | 0/84 (0%) |
| Wrong-hole approach | 1/84 (1.2%) |
| Wrong-hole insertion | 0/84 (0%) |
| Force above 15 N | 7/84 (8.3%) |
| Median peak force | 3.04 N |
| P90 peak force | 10.85 N |

These results were quite interesting because the model was actually getting to the correct hole much more consistently than the original insertion-based metrics suggested.

The biggest issue appears to be the transition from approaching the hole to achieving precise alignment and insertion.

These are interim results and should be updated when the complete evaluation finishes.

### Part 5 — Language generalization

One thing I wanted to investigate was how well the model handles instructions outside the wording it was trained on.

The evaluation includes different sentence structures, synonyms, short instructions and more conversational instructions.

I also wanted to evaluate the same initial scene with three different instructions to determine whether the policy had successfully learned the meaning of left, middle and right rather than associating a particular scene with one destination.

This is particularly interesting given the 97 matched scene triplets used during training.

The complete language evaluation and same-scene instruction study results were not available at the time of writing.

### Part 6 — Stress testing

I was particularly interested in how the policy performs under more challenging domain randomization, including conditions outside the training distribution.

The stress tests vary physical and visual parameters and evaluate grasping, targeting, alignment, insertion and contact forces.

Given the current insertion performance, I am particularly interested in which variations cause the VLA to lose its ability to grasp the peg or approach the correct hole.

The full stress-test results will be included with the evaluation outputs in the repository.

---

## Part 7 — Real-Arm Calibration

I did not complete the real-arm calibration within the available project time.

My intended approach would be to replay the recorded real ViperX joint commands in simulation and compare the resulting joint trajectories.

I would then fit the actuator parameters to reduce the discrepancy between the simulated and recorded robot motion, using held-out trajectories to evaluate whether the calibration generalizes.

The original and calibrated actuator configurations could then be evaluated using the same frozen VLA policy.

This would also help determine whether actuator tracking errors in the simulation are representative of the real robot.

---

## Compute Budget and Limitations

| Training stage | GPU-hours |
|---|---:|
| Selected VLA checkpoint | 4.44 |
| Cumulative VLA training | 5.67 |
| Total recorded training, including residual experiments | 13.66 |
| Assignment training limit | 12.00 |

The selected checkpoint's training time is included in the cumulative VLA total and is not an additional expense.

I exceeded the assigned training budget by approximately 1.66 GPU-hours, including the extended research experiments.

I should have implemented stricter budget enforcement before launching the longer RL experiments. In retrospect, I would also have spent more time validating the residual architecture and reward before committing GPU hours to training it.

The project was developed using an RTX 5080. Although memory usage was monitored, I did not independently validate the complete pipeline on a physical 8 GB GPU.

---

## Final Thoughts and What I Would Do Next

The demonstrator experiments showed that reliable insertion requires much more than reaching the correct Cartesian position. Grasp geometry, peg orientation, physical tracking and settling all played important roles.

The VLA evaluation ended up reinforcing this finding.

The model appears to have learned how to grasp the peg and transport it to the instructed destination. What it has not learned reliably is the precise alignment and contact behavior required to actually insert it.

If I had more time, I would prioritize:

1. **Targeted insertion demonstrations.** Generate more examples specifically focused on correcting orientation, recovering from misalignment and inserting the peg.
2. **Residual learning.** Validate the observation space, reward and activation mechanism through small experiments before committing to another long training run.
3. **Oracle analysis.** Continue investigating which corrections are feasible within the allowed residual action bound and how those corrections could be learned without privileged information.
4. **Simulation validation.** Run controlled experiments to verify the effects of domain randomization and benchmark different contact and solver configurations.
5. **Real-arm calibration.** Fit actuator parameters against recorded trajectories and evaluate the effect on the frozen policy.
6. **Inference optimization.** Improve the policy execution pipeline to get closer to sustained real-time 50 Hz control.

### Thoughts on AI-assisted development

Codex made it possible to implement and experiment with a much larger system within the time available.

The demonstrator evaluation loop, dataset generation pipeline and automated evaluation infrastructure were particularly useful examples of this.

However, some of the issues I encountered during residual RL training also highlighted the importance of independently verifying what the agent implemented before launching expensive experiments.

I think I would have benefited from spending more time reviewing the implementation and defining smaller validation experiments, particularly for RL, rather than immediately moving toward longer training runs.

The project did not ultimately achieve the learned insertion performance I wanted, but it provided a useful investigation into the gap between learning general manipulation behavior and learning precise, contact-rich control.