"""Compare latent recurrence with cue cycles, licks, and water deliveries."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/trial_recurrence.yaml')
    args = parser.parse_args()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    from omegaconf import OmegaConf
    from src.experiments.forecasting.trial_recurrence import run
    run(OmegaConf.load(args.config))


if __name__ == '__main__':
    main()
