"""Record expert actions against the state immediately before each control tick."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.demonstrator.demonstrator import execute_trial
from src.demonstrator.environment import Environment
from src.stress_testing.evaluate import EpisodeScore
from src.episode_generation.randomization import sample_scene


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def target_hole_pose(env, target):
    site = env.data.site(f"hole_{target}")
    return {"position_m": site.xpos.tolist(), "rotation_matrix": site.xmat.reshape(3, 3).tolist()}


def simulate(output, episode_id, seed, target, category, instruction):
    """Run and journal one attempt. Rendering can restart from its saved state trace."""
    output = Path(output)
    start = perf_counter()
    env = Environment()
    scene = sample_scene(seed, category)
    score = EpisodeScore(env, target)
    states, actions, qpos, forces = [], [], [], []

    def record(action):
        assert abs(env.data.time - len(actions) * env.control_dt) < 1e-8
        states.append(env.joint_state())
        actions.append(action)
        qpos.append(env.data.qpos.copy())

    def observe_result():
        score.update()
        forces.append(env.interval_peak_contact_force_n)

    env.before_action = record
    env.on_step = observe_result
    log = StringIO()
    with redirect_stdout(log):
        trace = execute_trial(env, target, scene=scene)
    assert len(trace) == len(states) == len(actions) == len(qpos) == len(forces)
    assert all(np.array_equal(state, next_state["state"])
               for state, next_state in zip(states[1:], trace))
    temporary = output / "traces" / f"{episode_id}.tmp.npz"
    np.savez_compressed(temporary, state=np.asarray(states), action=np.asarray(actions),
                        qpos=np.asarray(qpos), interval_peak_force_n=np.asarray(forces))
    temporary.replace(output / "traces" / f"{episode_id}.npz")
    result = {
        "episode_id": episode_id, "scene_seed": seed, "randomization_category": category,
        "instruction": instruction, "sampled_values": scene, "timesteps": len(states),
        "target_hole_pose": target_hole_pose(env, target),
        "included_in_training": False,
        "simulation_wall_s": perf_counter() - start, "log": log.getvalue().splitlines(),
        **score.result(),
    }
    atomic_json(output / "attempts" / f"{episode_id}.json", result)
    return result
