"""Repository and simulator asset paths shared across workflow stages."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
PART4_CONFIG_DIR = CONFIG_DIR / "part4"
TRAIN_CONFIG = CONFIG_DIR / "train_config.yaml"
PIPELINE_CONFIG = CONFIG_DIR / "pipeline_config.yaml"
SCENE_DIR = ROOT / "src" / "demonstrator" / "scene"
SUBMISSION_CHECKPOINT = ROOT / "models" / "smolvla-00109477"
