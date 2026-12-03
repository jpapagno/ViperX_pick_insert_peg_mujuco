"""Render recorded states directly into two bounded-memory RGB video streams."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import av
import mujoco
import numpy as np
from PIL import Image

from src.demonstrator.environment import Environment
from src.episode_generation.recording import atomic_json


FPS = 50
HEIGHT = 480
WIDTH = 640
CAMERAS = ("front", "wrist")
VIDEO_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)


def render_episode(output, attempt, *, failure=False):
    output = Path(output)
    episode_id = attempt["episode_id"]
    destination = output / ("failure_videos" if failure else "rendered") / episode_id
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "complete.json"
    if marker.exists():
        return
    start = perf_counter()
    env = Environment()
    env.reset(attempt["sampled_values"])
    with np.load(output / "traces" / f"{episode_id}.npz") as trace:
        positions = trace["qpos"]
    stride = 2 if failure else 1
    positions = positions[::stride]
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    histograms = np.zeros((len(CAMERAS), 3, 256), dtype=np.int64)
    sampled = 0
    with ExitStack() as stack:
        renderer = stack.enter_context(mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH))
        containers = [stack.enter_context(av.open(str(destination / f"{name}.mp4"), "w"))
                      for name in CAMERAS]
        streams = [container.add_stream("libx264", rate=FPS // stride) for container in containers]
        for stream in streams:
            stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "20", "g": "25", "threads": "1"}
        for tick, qpos in enumerate(positions):
            env.data.qpos[:] = qpos
            env.data.time = tick * stride / FPS
            mujoco.mj_kinematics(env.model, env.data)
            mujoco.mj_camlight(env.model, env.data)
            collect_stats = tick % 12 == 0
            sampled += collect_stats
            for i, (name, container, stream) in enumerate(zip(CAMERAS, containers, streams)):
                renderer.update_scene(env.data, camera=name, scene_option=options)
                rgb = renderer.render()
                if not failure and tick == 0:
                    Image.fromarray(rgb).save(destination / f"{name}.png")
                if collect_stats:
                    for c in range(3):
                        histograms[i, c] += np.bincount(rgb[::8, ::8, c].ravel(), minlength=256)
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                container.mux(stream.encode(frame))
        for container, stream in zip(containers, streams):
            container.mux(stream.encode())
    for name in CAMERAS:
        with av.open(str(destination / f"{name}.mp4")) as container:
            stream = container.streams.video[0]
            if stream.frames != len(positions) or stream.average_rate != FPS // stride:
                raise RuntimeError(f"Invalid encoded frame count or cadence for {episode_id} {name}")
    np.savez(destination / "stats.npz", histograms=histograms, sampled=sampled)
    atomic_json(marker, {"frames": len(positions), "render_wall_s": perf_counter() - start})


def video_stats(histogram, count):
    quantile_names = ("q01", "q10", "q50", "q90", "q99")
    probabilities = np.array([.01, .10, .50, .90, .99])
    intensity = np.arange(256)
    num_pixels = histogram.sum(axis=1)
    means = histogram @ intensity / num_pixels
    stds = np.sqrt((histogram * (intensity - means[:, None])**2).sum(axis=1) / num_pixels)
    bounds = [np.flatnonzero(channel) for channel in histogram]
    quantiles = np.stack([np.searchsorted(channel.cumsum(), probabilities * n)
                          for channel, n in zip(histogram, num_pixels)], axis=1)
    stats = {"min": np.array([b[0] for b in bounds]), "max": np.array([b[-1] for b in bounds]),
             "mean": means, "std": stds, "count": np.array([count])}
    stats.update(zip(quantile_names, quantiles))
    return stats
