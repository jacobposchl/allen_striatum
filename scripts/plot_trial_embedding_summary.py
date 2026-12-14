"""Plot cue-window activity and metadata on saved trial-level UMAPs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.trial_embedding_diagnostics import plot_summary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/trial_embedding_summary.yaml')
    args = parser.parse_args()
    plot_summary(OmegaConf.load(args.config))
