"""Plot raw firing rates and compare pre-optotagging rate changes with saved stability metrics."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.pre_opto_rate_stability import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pre_opto_rate_stability.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
