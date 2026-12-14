"""Compare behavior-only and behavior-plus-optotagging ISI violation ratios."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.contamination_domain_comparison import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/contamination_domain_comparison.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
