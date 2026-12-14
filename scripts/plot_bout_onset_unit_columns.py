"""Plot selected units in columns with chronological bout-aligned trial heatmaps."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.single_unit_bout_evolution import plot_unit_columns

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_onset_trio_20_9_465.yaml')
    parser.add_argument('--by-condition', action='store_true',
                        help='Split cached unit responses into choice/outcome panels and average within conditions')
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    if args.by_condition:
        from src.experiments.tuning.bout_unit_condition_panels import plot_condition_unit_columns
        plot_condition_unit_columns(cfg)
    else:
        plot_unit_columns(cfg)
