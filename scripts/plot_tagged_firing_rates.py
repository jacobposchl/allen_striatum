"""Plot tagged units' sliding-window firing rates on normalized session time."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.tagged_firing_rates import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/tagged_firing_rates.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
