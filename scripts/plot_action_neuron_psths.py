"""Plot cue-aligned left/right PSTHs for supported action-associated units."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.action_neuron_psths import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/action_neuron_psths.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
