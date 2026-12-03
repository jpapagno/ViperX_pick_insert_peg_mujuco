# Part 3 · SmolVLA fine-tuning

The assignment specifies `lerobot/smolvla_base` at `d9f33c94a60fb382c90dea2164c96845bd955e28`. CPU preflight downloads and verifies that snapshot. LeRobot 0.4.4 loads every checkpoint tensor strictly. The pinned SmolVLM2 snapshot supplies architecture configuration and tokenization assets. Run metadata records both snapshots, resolved paths and dependency versions.

Training uses all 300 successful, force-compliant episodes and 268,551 frames at 50 Hz. The front and wrist observations remain RGB. The state and absolute action are six joint angles in radians plus gripper travel in [0, 1], with 0 closed. SmolVLA pads these seven values to its pretrained 32-wide projections and slices predictions back to seven values. The processors use the demonstration state and action means and standard deviations. Native dataset windows are clamped to episode ends, and the adapter passes their padding mask to SmolVLA's flow-matching loss. Inference clamps the gripper command to the environment's valid range.

The policy uses one observation, a 50-action training chunk, ten integration steps, and a configurable execution horizon of ten actions by default. The vision-language backbone is frozen with 350,165,184 parameters. The expert and projections contribute 99,880,992 trainable parameters. The selected settings are BF16 mixed precision, LeRobot AdamW with a peak learning rate of 0.0001, and a 500-step warmup within a fixed 30,000-step cosine schedule. Training uses the schedule's configured floor after the decay completes. The benchmark tries batch four first and preserves effective batch four if VRAM requires smaller microbatches.

- `src/vla_fine_tuning/train.py`, `src/vla_fine_tuning/benchmark_training.py` and `src/vla_fine_tuning/training_runtime.py` provide CPU preflight, bounded GPU benchmarking and supervised training. LeRobot handles dataset reads, preprocessing, model loss, optimizer and scheduler configuration, and checkpoint serialization.
- [configs/train_config.yaml](../../configs/train_config.yaml) records the input settings. `requirements.txt` declares the dependencies. Select the CUDA 12.8 PyTorch backend with uv or the Docker `INSTALL_PART3` build argument.
- `src/policy.py` exposes `reset()` and `act(obs)`. `src/evaluate.py` adds the learned policy to the existing evaluation command. `docs/part3/paired_instructions.yaml` fixes the scene seed across the three language instructions.
- [scripts/windows/launch_training.ps1](../../scripts/windows/launch_training.ps1) starts the Windows supervisor through WMI. Linux can use a detached Docker container. Worker output, the launch command and PID, metrics, TensorBoard events, and checkpoint pointers live under `output/part3/training`.

## GPU accounting and recovery

The ledger charges single-GPU elapsed allocation time from worker launch through exit, including startup, validation and checkpointing. The initial other-training balance is zero because the workspace had no record of prior VLA or RL training. The assignment describes the 12-hour cap for VLA and RL training. Part 3 uses at most seven hours and keeps at least five hours available under the total cap. The ledger persists across resumes. If the supervisor disappears with a lease still open, a later supervisor conservatively charges that lease. The benchmark summary and JSON under `output/part3/benchmark` give the measured throughput and memory, the observed allocation and the resulting estimates.

The 10 warmup and 50 measured optimizer steps selected batch four. Throughput was 21.02 samples/s at 0.190 s/step. CUDA peaked at 2,107 MiB allocated and 2,164 MiB reserved. The device-wide peak was 11,681 MiB, 2,470 MiB above its baseline. Benchmark and GPU validation consumed 86.906 seconds (0.0241 GPU-hours), leaving 25,113.094 seconds (6.9759 GPU-hours) for the detached training run. The benchmark estimates 131,642 optimizer steps and 526,568 samples, equivalent to 1.96 dataset passes.

The host RTX 5080 has more than 8 GiB of physical VRAM and already runs other workloads. The run caps the CUDA allocator below 8 GiB, records device-wide usage and its increase from the pre-allocation baseline, and checks that both the reserved peak and observed increase remain below 7.5 GiB. Windows device-wide telemetry includes other processes, so the observed increase can include their activity. An actual 8 GiB card was unavailable for a hardware test.

Training saves an early recovery checkpoint at step 10 and approximately every 30 minutes thereafter. The worker stops updates before the hard deadline to leave time for a final checkpoint. Each completed checkpoint is published by renaming a staging directory and updating the latest pointer. Resume loads the optimizer, scheduler, RNG state and optimizer step from that pointer. The shuffled loader starts a new sampling order on resume. A failure before the initial checkpoint leaves no recoverable optimizer state.

## Windows commands

Run from the repository root in PowerShell.

```powershell
uv venv --python 3.12 output/part3/venv
uv pip install --python output/part3/venv/Scripts/python.exe --torch-backend cu128 -r requirements.txt
$py = 'output/part3/venv/Scripts/python.exe'
& $py -m src.vla_fine_tuning.train preflight
& $py -m src.vla_fine_tuning.benchmark_training
./scripts/windows/launch_training.ps1
Get-Content output/part3/training/training_status.json
Get-Content output/part3/training/training.log -Tail 20 -Wait
& $py -m src.vla_fine_tuning.train stop
./scripts/windows/launch_training.ps1 -Mode resume
& $py -m tensorboard.main --logdir output/part3/training/tensorboard
```

## Docker and evaluation

```sh
docker build --build-arg INSTALL_PART3=true -t viperx-part3 .
docker volume create viperx-hf-cache
docker run --rm --mount "type=bind,src=$PWD/output,dst=/workspace/output" -v viperx-hf-cache:/root/.cache/huggingface viperx-part3 /opt/part3/bin/python -m src.vla_fine_tuning.train preflight
docker run --rm --gpus 'device=0' --shm-size=1g --mount "type=bind,src=$PWD/output,dst=/workspace/output" -v viperx-hf-cache:/root/.cache/huggingface viperx-part3 /opt/part3/bin/python -m src.vla_fine_tuning.benchmark_training
docker run -d --name viperx-training --gpus 'device=0' --shm-size=1g --mount "type=bind,src=$PWD/output,dst=/workspace/output" -v viperx-hf-cache:/root/.cache/huggingface viperx-part3 /opt/part3/bin/python -m src.vla_fine_tuning.train train
docker exec viperx-training /opt/part3/bin/python -m src.vla_fine_tuning.train stop
```

For Docker recovery, start a new named container with the same mounts and the `resume` command. The preflight prepares the pinned cache on the platform where training runs. Keep the dataset's sibling `attempts` directory for its eligibility audit.

After training, use the same `--variations docs/part3/paired_instructions.yaml --episodes 5` for `--policy demonstrator` and `--policy vla`, with separate output directories. Compare `success` and `hole_entered` for each instruction at the same seed. For Docker evaluation, bind-mount the variations file or the docs directory. VLA evaluation accepts `--checkpoint` and `--execution-horizon`. Per-hole VLA scores and language-following results require a completed training checkpoint and were outside the launch verification.
