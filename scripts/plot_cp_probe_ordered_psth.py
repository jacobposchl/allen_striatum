"""Plot observed CP condition PSTHs ordered by the D1/D2 probe margin."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cp_probe_ordered_psth.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.cp_probe_ordered_psth import run
    run(OmegaConf.load(args.config))
