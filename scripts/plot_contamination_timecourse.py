"""Plot unsmoothed short-ISI fractions for tagged units rejected by contamination."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.contamination_timecourse import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/contamination_timecourse.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
