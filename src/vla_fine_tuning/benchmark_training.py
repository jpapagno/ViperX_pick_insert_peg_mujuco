"""Run the bounded, real-data Part 3 benchmark."""
import sys

from src.vla_fine_tuning.train import main

if __name__ == "__main__":
    sys.argv.insert(1, "benchmark")
    main()
