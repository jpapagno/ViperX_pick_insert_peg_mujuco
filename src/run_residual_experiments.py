"""Keep the script path used by existing Windows scheduled tasks."""

if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.insertion_learning.run_residual_experiments import main

    main()
