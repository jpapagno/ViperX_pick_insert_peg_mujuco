ARM_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")

# Match the position-actuator command limits in vx300s.xml.
ARM_COMMAND_LIMITS = (
    (-3.14158, 3.14158), (-1.85005, 1.25664), (-1.76278, 1.6057),
    (-3.14158, 3.14158), (-1.8675, 2.23402), (-3.14158, 3.14158),
)
