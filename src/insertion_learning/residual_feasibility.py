"""Diagnostic local authority of a residual at archived VLA insertion approaches."""
from pathlib import Path
from statistics import median

import mujoco
import numpy as np

from src.vla_fine_tuning.checkpoint_report import atomic_text
from src.insertion_learning.insertion_gate import InsertionGate
from src.demonstrator.robot import ARM_JOINTS, ARM_COMMAND_LIMITS
from src.paths import ROOT, SCENE_DIR


def write_feasibility(output, gate_settings):
    source = ROOT / "output/part3/evaluation/action_chunking/videos/h5"
    model = mujoco.MjModel.from_xml_path(str(SCENE_DIR / "scene.xml"))
    data = mujoco.MjData(model)
    gate = InsertionGate(gate_settings)
    q_indices = [model.joint(joint).qposadr[0] for joint in ARM_JOINTS]
    v_indices = [model.joint(joint).dofadr[0] for joint in ARM_JOINTS]
    finger = model.joint("left_finger").qposadr[0]
    tool = int(model.site("tcp").bodyid[0])
    low, high = np.array(ARM_COMMAND_LIMITS).T
    force = []
    bounds = (.015, .03, .06, .10)
    results = {bound: [] for bound in bounds}
    for path in sorted(source.glob("*.npz")):
        with np.load(path) as trace:
            ticks, positions = trace["telemetry"][:, 0], trace["qpos"]
            telemetry = trace["telemetry"]
        gate.reset()
        for tick in range(1, int(ticks[-1]) + 1):
            q = np.array([np.interp(tick, ticks, joint) for joint in positions.T])
            # The recordings contain measured finger position, rather than the commanded target.
            grip = np.clip((q[finger] - .021) / .036, 0, 1)
            state = np.r_[q[q_indices], grip]
            if not gate.update(state, state):
                continue
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            tip = data.site("peg_tip").xpos.copy()
            hole = data.site("hole_" + path.stem.split("-")[0]).xpos.copy()
            xy = hole[:2] - tip[:2]
            depth = hole[2] - tip[2]
            force.append(float(np.interp(tick, ticks, telemetry[:, 2])))
            jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jacp, jacr, tip, tool)
            cartesian = jacp[:, v_indices]
            angular = jacr[:, v_indices]
            axis = data.body("peg").xmat.reshape(3, 3)[:, 2]
            angle = np.cross(axis, np.array([0., 0., 1.]))
            target = np.r_[xy, -min(max(.020 - depth, 0), .003) if force[-1] <= 3 else 0, .03 * angle]
            matrix = np.vstack((cartesian, .03 * angular))
            command = np.linalg.solve(matrix.T @ matrix + .002 ** 2 * np.eye(6), matrix.T @ target)
            for bound in bounds:
                dq = np.clip(q[q_indices] + np.clip(command, -bound, bound), low, high) - q[q_indices]
                displacement = cartesian @ dq
                results[bound].append((float(np.linalg.norm(xy)), float(np.linalg.norm(xy - displacement[:2])),
                                       float(np.linalg.norm(displacement)), bool(np.any(abs(command) > bound)),
                                       float(depth)))
            break
    report = ["# Diagnostic oracle · local Jacobian feasibility", "",
              "Offline counterfactual at gate activation on archived frozen-VLA trajectories. "
              "The tool Jacobian treats the retained peg as rigidly attached. Measured finger position "
              "substitutes for the unavailable commanded target. Force uses archived interval telemetry. "
              "These predictions do not test contact dynamics, peg retention, or full insertion success.", "",
              "| Variant | Bound rad | Samples | Initial XY mm | Predicted remaining XY mm | "
              "Predicted Cartesian displacement mm | Requested saturation | Current depth mm |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for index, bound in enumerate(bounds, 1):
        rows = results[bound]
        if rows:
            x, error, motion, saturated, depth = zip(*rows)
            report.append(f"| O{index} | {bound:.3f} | {len(rows)} | {1000*median(x):.2f} | "
                          f"{1000*median(error):.2f} | {1000*median(motion):.2f} | "
                          f"{sum(saturated)/len(rows):.0%} | {1000*median(depth):.2f} |")
    report.extend(["", "O3 and O4 exceed the assignment action bound and are diagnostic only. "
                   "Oracle success, drops, and force-limit violations under correction were unmeasured."])
    atomic_text(output / "oracle_comparison.md", "\n".join(report) + "\n")


def write_audit(output, gate_settings):
    atomic_text(output / "implementation_audit.md", """# Part 4 implementation audit

| Question | Evidence and disposition |
| --- | --- |
| Depth and withdrawal | The scorer records both instantaneous valid target depth and historical maximum. Reward uses current depth. Historical maximum only triggers the once-per-episode 20 mm bonus. |
| Drop and early bonus | A dropped transition previously suppressed its entire depth term. E1 and derivatives charge the depth loss at that transition. E6 lowers the first-entry bonus from 10 to 3 and adds 10 at successful episode completion. |
| Gate and later failures | The pending last active action receives a discounted later terminal penalty if the episode ends while the gate is disabled. Inactive actions do not enter replay. |
| Replay and clipping | Replay stores the requested normalized action. The environment deterministically applies it to the current VLA command under joint limits. Training logs the frequency of actual joint-limit clipping. |
| Discounting and VLA queue | The VLA continues at 50 Hz with horizon five. E2 holds only the residual decision for up to five control steps. It aggregates rewards with per-step discounts and bootstraps with gamma raised to the actual duration. Gate exit and episode termination close the interval. |
| Lease truncation | An unfinished decision without a next observation is discarded. Completed intervals and pending gate exits are committed during checkpointing. |
| Observation parity | Both paths use the same residual feature builder, normalized measured state, and denormalized VLA actions. E4 derives TCP pose and velocities from the static arm chain with a sampled 240 ms history. No oracle variables reach SAC. |
| Force overshoot | Force is the maximum of ten physics substeps in a 20 ms control interval. A violating interval terminates the rollout without erasing its peak. Threshold and assignment scoring stay fixed. |
| Zero-residual discrepancy | The prior validation checked zero corrections at every step and matched the saved scene specifications and seeds. It preserved grasp but produced different force and entry outcomes from the cached baseline. The cause remains unresolved. |
| Instability | The worker rejects nonfinite SAC losses. Prior runs include sharp performance changes, which do not by themselves establish critic or gradient instability. |
""")
    write_feasibility(output, gate_settings)
