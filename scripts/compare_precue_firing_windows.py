"""Compare the original pre-cue rate window with the −3 to −1 s window."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.precue_firing_comparison import compare_windows


if __name__ == '__main__':
    compare_windows(
        ['results/experiments/precue_firing_distribution',
         'results/experiments/precue_firing_distribution_minus3_minus1'],
        'results/experiments/precue_firing_window_comparison',
    )
