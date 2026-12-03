"""Matched scenes and wording for instruction conditioning and language generalization."""

from src.demonstrator.demonstrator import TARGET_HOLES
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import sample_variation
from src.paths import ROOT


WORDING = {
    "nominal": lambda hole: TRAINING_INSTRUCTIONS[hole][0],
    "reworded": lambda hole: f"Put the peg in the hole on the {hole}." if hole != "middle"
    else "Put the peg in the hole at the center.",
    "changed_word_order": lambda hole: f"Into the {hole} hole, insert the peg.",
    "synonyms": lambda hole: f"Place the cylinder into the {hole} opening.",
    "short_instruction": lambda hole: f"{hole.capitalize()} hole, please.",
    "conversational": lambda hole: f"Can you pick up the peg and put it in the {hole} hole?",
}


def language_rows(categories, scenes):
    training = {text.casefold() for prompts in TRAINING_INSTRUCTIONS.values() for text in prompts}
    rows = []
    for name, prompt in categories.items():
        for i in range(scenes):
            seed = 75025001 + i
            for hole in TARGET_HOLES:
                scene, target = sample_variation({"target_hole": hole,
                                                  "peg_start": {"x_mm": [-.25, .25], "y_mm": [-.25, .25]}},
                                                 seed, ROOT)
                text = prompt(hole)
                if name != "nominal" and text.casefold() in training:
                    raise ValueError(f"Held-out wording overlaps training: {text}")
                rows.append({"scene_id": f"{name}-{i:02d}-{hole}", "variation": name, "seed": seed,
                             "inference_seed": seed, "target_hole": target, "instruction": text,
                             "sampled_values": scene})
    return rows
