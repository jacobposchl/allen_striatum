"""Summarize completed native-toolkit strategy evaluations."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.responses.foraging_strategy_plot import report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/foraging_strategy.yaml')
    args = parser.parse_args()
    report(OmegaConf.load(args.config))
