"""Training and held-out task wording for each target."""
from src.demonstrator.demonstrator import TARGET_HOLES

TRAINING_INSTRUCTIONS = {
    hole: (
        f"Insert the peg into the {hole} hole.",
        f"Place the peg in the {hole} hole.",
        "Insert the peg in the hole in the middle." if hole == "middle"
        else f"Insert the peg in the hole on the {hole}.",
    )
    for hole in TARGET_HOLES
}
HELD_OUT_INSTRUCTIONS = {
    "left": "Put the peg into the opening on the far left.",
    "middle": "The center hole is your target.",
    "right": "Pick up the peg and insert it into the rightmost opening.",
}
