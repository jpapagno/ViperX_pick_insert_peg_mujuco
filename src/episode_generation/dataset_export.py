"""Transactional export through the pinned LeRobot 0.4.4 v3 writer."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import numpy as np

from src.episode_generation.episode_video import CAMERAS, FPS, HEIGHT, VIDEO_KEYS, WIDTH, video_stats
from src.episode_generation.recording import atomic_json
from src.demonstrator.robot import ARM_JOINTS


DATASET_NAME = "local/viperx-peg-insertion"
JOINT_NAMES = [*ARM_JOINTS, "gripper"]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
    "action": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
    **{key: {"dtype": "video", "shape": (HEIGHT, WIDTH, 3),
             "names": ["height", "width", "channels"]} for key in VIDEO_KEYS},
}


class PreEncodedVideos:
    """Provide finalized MP4s through 0.4.4's streaming writer handoff."""
    def __init__(self):
        self.results = {}

    def finish_episode(self):
        return self.results

    def close(self):
        pass


def dataset_paths(output):
    current = output / "dataset"
    pending = output / "dataset.pending"
    previous = output / "dataset.previous"
    if previous.exists():
        if current.exists():
            shutil.rmtree(previous)
        else:
            previous.rename(current)
    return current, pending, previous


def exported_ids(current):
    if not current.exists():
        return []
    return json.loads((current / "attempt_ids.json").read_text(encoding="utf-8"))


def export_dataset(output, attempts):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if version("lerobot") != "0.4.4":
        raise RuntimeError("Install requirements.txt before exporting")
    current, pending, previous = dataset_paths(output)
    prior_ids = exported_ids(current)
    prior_set = set(prior_ids)
    additions = [a for a in attempts if a["episode_id"] not in prior_set]
    if not additions:
        return
    if any(not a["success"] for a in additions):
        raise ValueError("Only successful, force-compliant episodes may enter the dataset")
    if pending.exists():
        shutil.rmtree(pending)
    if current.exists():
        shutil.copytree(current, pending)
        dataset = LeRobotDataset(DATASET_NAME, root=pending, video_backend="pyav", vcodec="h264")
    else:
        dataset = LeRobotDataset.create(DATASET_NAME, fps=FPS, features=FEATURES, root=pending,
                                        robot_type="viperx_vx300s", video_backend="pyav", vcodec="h264")
    if dataset.meta.total_episodes != len(prior_ids):
        raise RuntimeError("Dataset metadata and attempt index disagree")

    videos = PreEncodedVideos()
    dataset._streaming_encoder = videos
    try:
        for attempt in additions:
            episode_id = attempt["episode_id"]
            source = output / "rendered" / episode_id
            if not (source / "complete.json").exists():
                raise RuntimeError(f"Video rendering has not completed for {episode_id}")
            length = attempt["timesteps"]
            videos.results = {}
            with np.load(source / "stats.npz") as stats:
                for i, (name, key) in enumerate(zip(CAMERAS, VIDEO_KEYS)):
                    # The writer consumes temporary files. Keep the staged originals for recovery.
                    temp_dir = pending / f"video-temp-{name}"
                    temp_dir.mkdir()
                    movie = temp_dir / f"{name}.mp4"
                    shutil.copyfile(source / movie.name, movie)
                    videos.results[key] = movie, video_stats(stats["histograms"][i], int(stats["sampled"]))
            buffer = dataset.create_episode_buffer()
            with np.load(output / "traces" / f"{episode_id}.npz") as trace:
                buffer.update({"observation.state": trace["state"], "action": trace["action"]})
            buffer.update(size=length, task=[attempt["instruction"]] * length,
                          frame_index=np.arange(length), timestamp=np.arange(length) / FPS)
            buffer.update({key: [None] * length for key in VIDEO_KEYS})
            dataset.save_episode(episode_data=buffer, parallel_encoding=False)
    finally:
        dataset.finalize()
    del dataset
    atomic_json(pending / "attempt_ids.json", prior_ids + [a["episode_id"] for a in additions])
    validate_dataset(pending, output, additions[0], len(prior_ids))
    if current.exists():
        current.rename(previous)
    pending.rename(current)
    if previous.exists():
        shutil.rmtree(previous)


def validate_dataset(root, output, first_attempt, episode_index):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(DATASET_NAME, root=root, video_backend="pyav")
    assert dataset.fps == FPS
    assert dataset.num_episodes == len(exported_ids(root))
    episode = dataset.meta.episodes[episode_index]
    low, high = episode["dataset_from_index"], episode["dataset_to_index"]
    assert high - low == first_attempt["timesteps"]
    source = output / "traces" / f"{first_attempt['episode_id']}.npz"
    with np.load(source) as trace:
        for frame in (0, min(1, high - low - 1), high - low - 1):
            row = dataset[low + frame]
            assert row["frame_index"].item() == frame
            assert row["episode_index"].item() == episode_index
            assert abs(row["timestamp"].item() - frame / FPS) < 1e-6
            assert row["task"] == first_attempt["instruction"]
            assert np.array_equal(row["observation.state"].numpy(), trace["state"][frame])
            assert np.array_equal(row["action"].numpy(), trace["action"][frame])
            for key in VIDEO_KEYS:
                # LeRobot decodes stored RGB into normalized CHW tensors.
                assert tuple(row[key].shape) == (3, HEIGHT, WIDTH)
                assert np.isfinite(row[key].numpy()).all()
