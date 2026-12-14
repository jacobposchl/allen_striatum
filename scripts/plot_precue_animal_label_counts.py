"""Show D1/D2 animal representation in the pre-cue firing-rate analysis."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.precue_firing_comparison import plot_animal_label_counts


if __name__ == '__main__':
    plot_animal_label_counts('results/experiments/precue_firing_distribution',
                             'results/experiments/precue_animal_label_counts')
