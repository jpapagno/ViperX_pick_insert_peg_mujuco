"""LeRobot SmolVLA deployment for the assignment observation dict."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from draccus import decode
from huggingface_hub import snapshot_download
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from src.demonstrator.robot import ARM_COMMAND_LIMITS
from src.paths import ROOT, SUBMISSION_CHECKPOINT

BASE_REPO = "lerobot/smolvla_base"
BASE_REVISION = "d9f33c94a60fb382c90dea2164c96845bd955e28"
BACKBONE_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
CAMERAS = ("observation.images.front", "observation.images.wrist")
STATE = "observation.state"
ARM_LOW, ARM_HIGH = np.asarray(ARM_COMMAND_LIMITS, dtype=np.float32).T


def snapshot(repo, revision, *, download=False, files=None):
    path = Path(snapshot_download(repo, revision=revision, local_files_only=not download,
                                  allow_patterns=files))
    if path.name != revision:
        raise RuntimeError(f"Resolved {repo} to {path.name}, expected {revision}")
    return path


def backbone_path(download=False):
    return snapshot(BACKBONE_REPO, BACKBONE_REVISION, download=download,
                    files=["*.json", "*.txt", "*.jinja", "*.model"])


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(weights, device):
    # Pass the device explicitly so CPU validation never initializes CUDA.
    raw = read_json(weights / "config.json")
    if raw.pop("type") != "smolvla":
        raise ValueError("Expected an SmolVLA checkpoint")
    # A strict load supplies every backbone weight. Inference also needs the config and tokenizer.
    bundled_backbone = weights / "backbone"
    backbone = bundled_backbone if bundled_backbone.is_dir() else backbone_path()
    raw.update(device=device, load_vlm_weights=False, vlm_model_name=str(backbone))
    return decode(SmolVLAConfig, raw)


def model_path(checkpoint):
    checkpoint = Path(checkpoint)
    return checkpoint / "pretrained_model" if (checkpoint / "pretrained_model").is_dir() else checkpoint


def default_checkpoint():
    if override := os.environ.get("VIPERX_CHECKPOINT"):
        return Path(override)
    if SUBMISSION_CHECKPOINT.is_dir():
        return SUBMISSION_CHECKPOINT
    pointer = ROOT / "output/part3/training/latest_checkpoint.json"
    return pointer.parent / read_json(pointer)["path"]


class Policy:
    def __init__(self, checkpoint=None, *, device="cuda", execution_horizon=None,
                 residual_checkpoint=None, final=None):
        self.residual = None
        selection = ROOT / "output/pipeline/selected_final.json"
        if final or (final is None and checkpoint is None and not os.environ.get("VIPERX_CHECKPOINT")
                     and selection.exists()):
            if selection.exists() and residual_checkpoint is None and checkpoint is None:
                selected = read_json(selection)
                checkpoint = ROOT / selected["vla"]
                residual_checkpoint = ROOT / selected["residual"] if selected["residual"] else None
                if execution_horizon is None:
                    execution_horizon = selected["execution_horizon"]
            elif checkpoint is None and residual_checkpoint is None and SUBMISSION_CHECKPOINT.is_dir():
                checkpoint = SUBMISSION_CHECKPOINT
            elif residual_checkpoint is None:
                raise ValueError("Supply --residual-checkpoint or use the selected final policy")
        if checkpoint is None:
            checkpoint = default_checkpoint()
        weights = model_path(checkpoint)
        model_file = weights / "model.safetensors"
        if weights.resolve() == SUBMISSION_CHECKPOINT and (
            not model_file.is_file() or model_file.stat().st_size < 1024
        ):
            raise FileNotFoundError("Packaged SmolVLA weights are missing. Run git lfs pull from the checkout.")
        config = load_config(weights, "cpu")
        horizon = config.n_action_steps if execution_horizon is None else execution_horizon
        if not 1 <= horizon <= config.chunk_size:
            raise ValueError(f"Execution horizon must be between 1 and {config.chunk_size}")
        config.n_action_steps = horizon
        self.model = SmolVLAPolicy.from_pretrained(weights, config=config, strict=True).to(device)
        config.device = device
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=str(weights),
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": config.vlm_model_name},
            },
        )
        self.model.eval()
        if residual_checkpoint is not None:
            from src.insertion_learning.residual import load_controller

            self.model.requires_grad_(False)
            self.residual = load_controller(residual_checkpoint, checkpoint)
        self.reset()

    def reset(self):
        self.model.reset()
        if self.residual is not None:
            self.residual.reset()

    @property
    def needs_state(self):
        return self.residual is not None

    @property
    def needs_observation(self):
        # With one observation and absolute actions, queued steps use only the native action queue.
        return (self.model.config.n_obs_steps != 1 or self.model.config.adapt_to_pi_aloha
                or not self.model._queues["action"])

    @torch.inference_mode()
    def act(self, obs):
        base = self._base_action(obs)
        return base if self.residual is None else self.residual.act(obs[STATE], base)

    def _base_action(self, obs):
        if not self.needs_observation:
            return self._action_array(self.model.select_action({}))
        state = np.asarray(obs[STATE], dtype=np.float32)
        if state.shape != (7,) or not np.isfinite(state).all() or not isinstance(obs["task"], str):
            raise ValueError("Expected seven finite state values and a task string")
        batch = {STATE: torch.from_numpy(state.copy()), "task": obs["task"]}
        for key in CAMERAS:
            frame = np.asarray(obs[key])
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"{key} must be a 480×640 uint8 RGB frame")
            batch[key] = torch.from_numpy(frame.copy()).permute(2, 0, 1).float().div_(255)
        return self._action_array(self.model.select_action(self.preprocess(batch)))

    def _action_array(self, action):
        action = self.postprocess(action)
        result = action.squeeze(0).to(dtype=torch.float32).cpu().numpy().copy()
        if result.shape != (7,) or not np.isfinite(result).all():
            raise RuntimeError("SmolVLA must return seven finite absolute targets")
        result[-1] = np.clip(result[-1], 0.0, 1.0)
        result[:6] = np.clip(result[:6], ARM_LOW, ARM_HIGH)
        return result
