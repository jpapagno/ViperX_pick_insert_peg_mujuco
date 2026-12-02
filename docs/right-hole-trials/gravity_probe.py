"""Run the existing right-hole controller with actuator gravity compensation."""
import numpy as np

from demonstrator import execute_trial, hole_position, peg_tip
from environment import Environment
from robot import ARM_JOINTS


class GravityProbe(Environment):
    def step(self, action):
        action = action.copy()
        for index, name in enumerate(ARM_JOINTS):
            dof = self.model.joint(name).dofadr[0]
            gain = self.model.actuator(name).gainprm[0]
            action[index] += self.data.qfrc_bias[dof] / gain
        return super().step(action)


env = GravityProbe()
execute_trial(env, "right")
hole = hole_position(env, "right")
tip = peg_tip(env)
print("METRICS", 1000 * (hole[2] - tip[2]), env.peak_contact_force_n, env.data.time,
      1000 * np.linalg.norm(hole[:2] - tip[:2]))
