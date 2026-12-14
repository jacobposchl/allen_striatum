"""Fit a December 10 cell-type probe or evaluate its unchanged March 31 transfer."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cell_type_session_transfer.yaml')
    parser.add_argument('--stage', choices=['fit-source', 'evaluate'], required=True)
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.cell_type_session_transfer import fit_source, evaluate_transfer
    cfg = OmegaConf.load(args.config)
    (fit_source if args.stage == 'fit-source' else evaluate_transfer)(cfg)
