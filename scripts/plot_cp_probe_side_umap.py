"""Color the saved CP category-mean UMAP by outcome-probe decisions."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cp_condition_umap.yaml')
    parser.add_argument('--probe', default='results/experiments/trial_reconstruction/mar31_frozen_dec10_cell_type_transfer_100epochs/cell_type_transfer/source_classifier.joblib')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.cp_probe_side_umap import run
    cfg = OmegaConf.load(args.config)
    cfg.probe = args.probe
    run(cfg)
