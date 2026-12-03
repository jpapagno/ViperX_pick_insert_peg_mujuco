# ViperX 300S peg insertion in MuJoCo

A simulated ViperX 300S arm picks up a peg and inserts it into the left, middle, or right hole named in a language instruction. The project includes a scripted demonstrator, a randomized LeRobot dataset, a fine-tuned SmolVLA policy, and evaluation of grasp, approach, and contact-rich insertion.

## Scripted demonstrator vs. SmolVLA

Both runs start from the same MuJoCo scene and target the middle hole. Select either sped-up preview to open the full-speed MP4.

| Scripted demonstrator | Fine-tuned SmolVLA inference |
| :---: | :---: |
| [![The scripted controller picks up the peg and inserts it into the middle hole](docs/figures/scripted-demonstrator.gif)](docs/figures/scripted-demonstrator.mp4) | [![SmolVLA picks up the peg and partially inserts it into the middle hole](docs/figures/smolvla-inference.gif)](docs/figures/smolvla-inference.mp4) |
| Successful insertion at **26.5 mm**. | Reached **4.8 mm** before losing the peg. Success requires **20 mm**. |

## Installation

Run the commands from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) to create a Python 3.12 environment. [requirements.txt](requirements.txt) covers simulation, dataset generation, training, and evaluation.

Choose your platform to see its setup commands.

<details name="installation-platform">
<summary>Windows (PowerShell)</summary>

For simulation and dataset tools, use the CPU build of PyTorch.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend cpu -r requirements.txt
& .venv/Scripts/python.exe -m src.demonstrator.run_demonstrator --hole left
```

The MuJoCo viewer shows the scripted pick-and-insert trial. Add `--headless` to run with offscreen rendering and print the front and wrist camera shapes.

For SmolVLA training and the submission evaluator, install the CUDA 12.8 PyTorch backend on a machine with a compatible NVIDIA GPU and driver. The [Windows training launcher](scripts/windows/launch_training.ps1) defaults to this environment path.

```powershell
uv venv --python 3.12 output/part3/venv
uv pip install --python output/part3/venv/Scripts/python.exe --torch-backend cu128 -r requirements.txt
& output/part3/venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"
```

Training preflight requires the exported LeRobot dataset and prepares the pinned Hugging Face model cache. See the [fine-tuning guide](docs/part3/implementation_summary.md) for setup and recovery.

</details>

<details name="installation-platform">
<summary>Linux or macOS</summary>

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt
.venv/bin/python -m src.demonstrator.run_demonstrator --hole left --headless
```

On Linux with NVIDIA graphics and Docker GPU support, use the included Compose configuration to run the viewer through noVNC at `http://localhost:6080`.

```sh
docker compose up -d --build
docker compose exec mujoco-dev python -m src.demonstrator.run_demonstrator --hole left
```

The default image uses CPU PyTorch. For the CUDA training image, run `docker build --build-arg INSTALL_PART3=true -t viperx-part3 .`. The [Docker training commands](docs/part3/implementation_summary.md#docker-and-evaluation) show how to mount the dataset, checkpoints, and model cache.

</details>

## Run the packaged SmolVLA policy

The [inference checkpoint](models/smolvla-00109477/README.md) includes the fine-tuned weights, processors, and tokenizer. With Git LFS installed, run `git lfs pull` to retrieve the weights. The commands below run one episode per target hole on one GPU and save the results and camera frames under `output/packaged-vla`.

```sh
mkdir -p output
docker build --build-arg INSTALL_PART3=true -t viperx-part3 .
docker run --rm --gpus device=0 \
  --mount "type=bind,src=$PWD/models,dst=/workspace/models,readonly" \
  --mount "type=bind,src=$PWD/output,dst=/workspace/output" \
  viperx-part3 python src/evaluate.py \
  --variations docs/part3/paired_instructions.yaml --episodes 1 --policy vla \
  --output output/packaged-vla
```

The packaged checkpoint defaults to five actions per inference. In a fresh checkout, `--policy final` runs the same frozen SmolVLA policy because no residual met the selection criteria.

## Project workflow

[sim_params.yaml](sim_params.yaml) holds the simulation and randomization settings. Training and pipeline settings live in [configs/](configs/), with insertion experiment presets in [configs/part4/](configs/part4/). The [Windows pipeline launcher](scripts/windows/launch_pipeline.ps1) registers the end-to-end workflow in Task Scheduler.

| Stage | Implementation | Details |
| --- | --- | --- |
| Simulation and scripted control | [src/demonstrator](src/demonstrator/) | MuJoCo scene, inverse kinematics, peg grasp, force-limited insertion, and spiral recovery. |
| Dataset engineering | [src/episode_generation](src/episode_generation/) | Randomized physics and visuals, front and wrist RGB at 50 Hz, language variants, and LeRobot export with force and depth checks. See the [dataset report](docs/part2/dataset-generation.md). |
| SmolVLA fine-tuning | [src/vla_fine_tuning](src/vla_fine_tuning/) | Frozen vision-language backbone with a fine-tuned action expert and projections. See the [training guide](docs/part3/implementation_summary.md) and [checkpoint evaluation](docs/part3/checkpoint_evaluation.md). |
| Contact-rich insertion | [src/insertion_learning](src/insertion_learning/) | Residual control, insertion gating, and feasibility experiments. See the [residual RL notes](docs/eng_report/cleaned_up.md#part-4--residual-rl). |
| Evaluation | [src/stress_testing](src/stress_testing/) and [src/language_generalization](src/language_generalization/) | [Domain randomization](docs/part6_variations.yaml), [held-out wording](docs/part5/README.md), and matched-scene instruction conditioning. |
| Calibration | [src/calibration](src/calibration/) | Simulator gripper checks and [calibration evidence](docs/robot-calibration/README.md). |

## Final report

The [engineering report](docs/eng_report/cleaned_up.md) covers the project decisions, experiments, and limitations.

**Dataset and training.** The scripted controller produced 300 accepted demonstrations in 304 attempts. The export contains 100 episodes per hole and 268,551 frames per camera. SmolVLA was fine-tuned on language instructions, two RGB views, six joint angles, and gripper state. The selected checkpoint is **00109477** at **109,477 optimizer steps**, with **five actions executed per inference**. It used **4.4397 GPU-hours** of training. Cumulative VLA training used **4.9010 GPU-hours**.

**Nominal evaluation.** All 20 trials retained the peg and approached the instructed hole within 10 mm. Nineteen approached within 5 mm, 16 within 2 mm, and five reached at least 2 mm of entry. There was one force violation and **0/20 official insertion successes**. The official rule requires at least 20 mm of insertion in the instructed hole within 30 seconds, no wrong-hole insertion, and a whole-episode peak peg–fixture force of 15 N or less.

**Submission evaluation.** The completed nominal trials are part of the 280-episode robustness suite. The matched-scene conditioning and wording suites plan 30 and 90 episodes, respectively. The nominal results above are from the completed nominal cohort. For the latest scored counts, per-condition tables, exact prompts, and plot links, open the [generated evaluation report](output/submission_evaluations/combined_summary.md) in a checkout with the run outputs. The report and progress files are generated locally under the Git-ignored `output/` directory.

Read current progress from the repository root.

```powershell
Get-Content output/submission_evaluations/progress.json
```

```sh
cat output/submission_evaluations/progress.json
```
