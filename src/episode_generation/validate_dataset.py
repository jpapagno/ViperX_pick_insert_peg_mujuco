"""Audit a published Part 2 dataset against its source attempts and videos."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import av
import mujoco
import numpy as np
import pyarrow as pa
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from src.episode_generation.dataset_export import DATASET_NAME, FEATURES, exported_ids
from src.demonstrator.demonstrator import TARGET_HOLES
from src.demonstrator.environment import Environment
from src.episode_generation.episode_video import FPS, HEIGHT, VIDEO_KEYS, WIDTH
from src.episode_generation.generate_dataset import group, quotas
from src.episode_generation.instructions import HELD_OUT_INSTRUCTIONS, TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import CATEGORIES, NOMINAL, sample_scene
from src.episode_generation.recording import atomic_json, target_hole_pose


FRAME_COLUMNS = ("index", "episode_index", "frame_index", "timestamp",
                 "task_index", "observation.state", "action")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_of_vectors(column):
    array = column.combine_chunks()
    assert pa.types.is_list(array.type) or pa.types.is_fixed_size_list(array.type)
    assert array.type.value_type == pa.float32()
    return array.flatten().to_numpy().reshape(-1, 7)


def frame_vectors(table, start, index, task_index, state, action):
    size = len(state)
    assert len(table) == size
    assert np.array_equal(table["index"].to_numpy(), start + np.arange(size))
    assert np.all(table["episode_index"].to_numpy() == index)
    assert np.array_equal(table["frame_index"].to_numpy(), np.arange(size))
    assert np.all(table["task_index"].to_numpy() == task_index)
    assert np.array_equal(table["timestamp"].to_numpy(), (np.arange(size) / FPS).astype(np.float32))
    for key, vector in (("observation.state", state), ("action", action)):
        assert vector.dtype == np.float32 and vector.shape == (size, 7)
        assert np.isfinite(vector).all() and np.all((vector[:, -1] >= 0) & (vector[:, -1] <= 1))
        assert np.array_equal(array_of_vectors(table[key]), vector), (index, key)


def video_ranges(metadata, dataset, index, count, ends):
    for key in VIDEO_KEYS:
        prefix = f"videos/{key}"
        path = dataset.meta.video_path.format(
            video_key=key, chunk_index=metadata[f"{prefix}/chunk_index"],
            file_index=metadata[f"{prefix}/file_index"],
        )
        begin = metadata[f"{prefix}/from_timestamp"] * FPS
        end = metadata[f"{prefix}/to_timestamp"] * FPS
        assert abs(begin - ends[path]) < 1e-5, (index, key, begin, ends[path])
        ends[path] += count
        assert abs(end - ends[path]) < 1e-5, (index, key, end, ends[path])


def audit_video_files(root, ends):
    assert set((root / "videos").rglob("*.mp4")) == {root / path for path in ends}
    for path, count in ends.items():
        with av.open(str(root / path)) as video:
            stream = video.streams.video[0]
            assert (stream.width, stream.height, stream.average_rate) == (WIDTH, HEIGHT, FPS)
            assert stream.frames == count, (path, stream.frames, count)
            pts = [float(packet.pts * stream.time_base) for packet in video.demux(stream)
                   if packet.pts is not None]
            assert len(pts) == count
            assert np.allclose(pts, np.arange(count) / FPS, atol=1e-7, rtol=0), path


def compare_images(dataset, output, samples):
    """Decode real LeRobot rows and compare each camera with the recorded pose."""
    env = Environment()
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    errors = defaultdict(list)
    with mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH) as renderer:
        for index, (start, attempt) in samples.items():
            env.reset(attempt["sampled_values"])
            with np.load(output / "traces" / f"{attempt['episode_id']}.npz") as trace:
                for tick in (0, attempt["timesteps"] // 2, attempt["timesteps"] - 1):
                    env.data.qpos[:] = trace["qpos"][tick]
                    env.data.time = tick / FPS
                    mujoco.mj_forward(env.model, env.data)
                    row = dataset[start + tick]
                    assert row["task"] == attempt["instruction"]
                    assert row["episode_index"].item() == index
                    for key in VIDEO_KEYS:
                        image = row[key].numpy()
                        assert image.shape == (3, HEIGHT, WIDTH) and image.dtype == np.float32
                        assert np.isfinite(image).all() and 0 <= image.min() <= image.max() <= 1
                        renderer.update_scene(env.data, camera=key.split(".")[-1], scene_option=options)
                        rgb = renderer.render()
                        decoded = image.transpose(1, 2, 0) * 255
                        error = float(np.abs(decoded - rgb).mean())
                        assert error < 10, (index, tick, key, error)
                        errors[key].append(error)
    return {key: {"frames_checked": len(values), "max_mean_abs_rgb_error": max(values)}
            for key, values in errors.items()}


def audit(output, expected):
    root = output / "dataset"
    ids = exported_ids(root)
    assert len(ids) == expected and len(set(ids)) == expected
    published = set(ids)
    # Individual records are atomic. Read by ID so concurrent generation cannot
    # make the completed milestone depend on an in-flight batch.
    attempts = {idx: read_json(output / "attempts" / f"{idx}.json") for idx in ids}
    dataset = LeRobotDataset(DATASET_NAME, root=root, video_backend="pyav")
    assert dataset.num_episodes == expected and dataset.fps == FPS
    assert dataset.meta.info["splits"] == {"train": f"0:{expected}"}
    for key, spec in FEATURES.items():
        exported = dataset.features[key]
        assert exported["dtype"] == spec["dtype"]
        assert tuple(exported["shape"]) == spec["shape"]
        assert exported["names"] == spec["names"]
    assert set(dataset.features) == set(FEATURES) | set(FRAME_COLUMNS)
    table = dataset.hf_dataset.select_columns(list(FRAME_COLUMNS)).with_format("arrow")
    counts = Counter(group(a) for a in attempts.values())
    assert counts == Counter({key: v for key, v in quotas(expected, CATEGORIES).items() if v})
    task_text = set(a["instruction"] for a in attempts.values())
    assert task_text == {text for pool in TRAINING_INSTRUCTIONS.values() for text in pool}
    assert task_text.isdisjoint(HELD_OUT_INSTRUCTIONS.values())
    assert {a["episode_id"] for a in attempts.values() if a["included_in_training"]} == published

    samples = {}
    initial = {}
    highest_force = 0.
    checked_groups = set()
    ends = defaultdict(int)
    cursor = 0
    nominal_traces = {}
    layout = Environment()
    peg_joint = layout.model.joint("peg_free").qposadr[0]
    peg_tip_offset = layout.model.site("peg_tip").pos
    peg_radius = layout.model.geom("peg").size[0]
    for i, idx in enumerate(ids):
        a = attempts[idx]
        target = a["target_hole"]
        category = a["randomization_category"]
        scene = a["sampled_values"]
        s = (category, a["scene_seed"])
        count = a["timesteps"]
        assert a["scene_seed"] < 1 << 63 and scene == sample_scene(a["scene_seed"], category)
        assert a["success"] and target == a["hole_entered"]
        assert 0 < a["insertion_time_s"] <= a["duration_s"] <= 30
        assert a["insertion_depth_mm"] >= 20 and 0 <= a["peak_contact_force_N"] <= 15
        assert not a["failure_mode"] and count == round(a["duration_s"] * FPS)
        assert a["instruction"] in TRAINING_INSTRUCTIONS[target]
        assert scene["radial_clearance_mm"] == NOMINAL["radial_clearance_mm"]
        assert scene["action_latency_ms"] == 0 and scene["actuator"] == "calibrated"
        highest_force = max(highest_force, a["peak_contact_force_N"])
        metadata = dataset.meta.episodes[i]
        assert metadata["tasks"] == [a["instruction"]]
        assert metadata["dataset_from_index"] == cursor
        assert metadata["dataset_to_index"] == cursor + count
        assert metadata["length"] == count
        task_index = dataset.meta.get_task_index(a["instruction"])
        with np.load(output / "traces" / f"{idx}.npz") as trace:
            state, action, qpos = trace["state"], trace["action"], trace["qpos"]
            assert np.max(trace["interval_peak_force_n"]) == a["peak_contact_force_N"]
            assert np.array_equal(qpos[0], initial.setdefault(s, qpos[0].copy())), s
            frame_vectors(table[cursor:cursor + count], cursor, i, task_index, state, action)
            layout.reset(scene)
            hole = layout.data.site(f"hole_{target}").xpos
            if "target_hole_pose" in a:
                assert a["target_hole_pose"] == target_hole_pose(layout, target)
            rotation = np.empty(9)
            # The first successful depth tick precedes release and is present in the trace.
            entered = round(a["insertion_time_s"] * FPS)
            mujoco.mju_quat2Mat(rotation, qpos[entered, peg_joint + 3:peg_joint + 7])
            tip = qpos[entered, peg_joint:peg_joint + 3] + rotation.reshape(3, 3) @ peg_tip_offset
            assert (hole[2] - tip[2]) >= .020 - 1e-12
            assert np.linalg.norm((tip - hole)[:2]) <= peg_radius + scene["radial_clearance_mm"][target] / 1000
            if category == "nominal":
                nominal_traces[target] = (state, action, qpos)
            if category == "visuals":
                for values, baseline in zip((state, action, qpos), nominal_traces[target]):
                    assert np.array_equal(values, baseline), (target, idx)
        video_ranges(metadata, dataset, i, count, ends)
        if group(a) not in checked_groups or i == len(ids) - 1:
            samples[i] = (cursor, a)
            checked_groups.add(group(a))
        cursor += count
    assert cursor == dataset.num_frames == len(table)
    for key in VIDEO_KEYS:
        assert sum(n for path, n in ends.items() if f"/{key}/" in path) == cursor
    audit_video_files(root, ends)
    image_checks = compare_images(dataset, output, samples)

    by_scene = defaultdict(set)
    for a in attempts.values():
        by_scene[(a["randomization_category"], a["scene_seed"])].add(a["target_hole"])
    return {
        "validated_episodes": expected, "frames_per_camera": cursor,
        "counts": {f"{category}/{hole}": n for (category, hole), n in counts.items()},
        "accepted_instructions": dict(Counter(a["instruction"] for a in attempts.values())),
        "fully_matched_scenes": sum(holes == set(TARGET_HOLES) for holes in by_scene.values()),
        "total_scenes": len(by_scene), "peak_accepted_force_N": highest_force,
        "video_files": len(ends), "decoded_samples": image_checks,
    }


def audit_attempt_archive(output, published_ids):
    """Check the completed journal, including rejected attempts and video examples."""
    rows = read_json(output / "episodes.json")
    jobs = read_json(output / "jobs.json")
    summary = read_json(output / "summary.json")
    published = set(published_ids)
    by_id = {row["episode_id"]: row for row in rows}
    assert len(by_id) == len(rows) == len(jobs) == summary["attempted"]
    assert {path.stem for path in (output / "attempts").glob("*.json")} == set(by_id)
    failures = Counter()
    failure_examples = set()
    for job in jobs:
        idx = job["episode_id"]
        row = by_id[idx]
        assert row == read_json(output / "attempts" / f"{idx}.json")
        assert row["scene_seed"] == job["seed"] and row["instruction"] == job["instruction"]
        assert row["randomization_category"] == job["category"] and row["target_hole"] == job["target"]
        assert row["included_in_training"] == (idx in published)
        if row["success"]:
            continue
        mode = row["failure_mode"]
        assert mode and idx not in published
        with np.load(output / "traces" / f"{idx}.npz") as trace:
            n = row["timesteps"]
            assert trace["state"].shape == trace["action"].shape == (n, 7)
            assert np.max(trace["interval_peak_force_n"]) == row["peak_contact_force_N"]
        directory = output / "failure_videos" / idx
        if (directory / "complete.json").exists():
            assert all((directory / f"{camera}.mp4").stat().st_size > 0
                       for camera in ("front", "wrist"))
            failure_examples.add(mode)
        failures[mode] += 1
    assert set(failures) == failure_examples
    assert sum(failures.values()) + summary["successful_before_filtering"] == len(rows)
    assert summary["accepted"] == len(published)
    return {"attempts_checked": len(rows), "failed_attempts": dict(failures),
            "representative_video_modes": sorted(failure_examples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Generation output directory")
    parser.add_argument("--episodes", required=True, type=int, help="Expected published episode count")
    parser.add_argument("--final", action="store_true", help="Audit the finished attempt archive too")
    args = parser.parse_args()
    report = audit(args.output, args.episodes)
    if args.final:
        report.update(audit_attempt_archive(args.output, exported_ids(args.output / "dataset")))
    atomic_json(args.output / f"audit-{args.episodes:03d}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
