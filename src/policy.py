"""Expose the submission policy when imported from the source directory."""

if not __package__:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vla_fine_tuning.policy import Policy

__all__ = ["Policy"]
