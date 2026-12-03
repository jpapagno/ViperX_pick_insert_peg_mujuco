"""Run the submission evaluator using its original script path."""

if not __package__:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stress_testing.evaluate import EpisodeScore, learned_trial, main, variation_list

__all__ = ["EpisodeScore", "learned_trial", "main", "variation_list"]


if __name__ == "__main__":
    main()
