"""Show sequential filtering and recovery when each filter is removed."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.unit_filter_attrition import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/unit_filter_audit.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
