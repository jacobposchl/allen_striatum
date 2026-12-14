"""Compare task effects across hemisphere, cell type, and region with mouse-level inference."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_rate_group_comparisons import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/choice_rate_group_comparisons.yaml')
    args = parser.parse_args()
    require_compute()
    run(OmegaConf.load(resolve(args.config)))
