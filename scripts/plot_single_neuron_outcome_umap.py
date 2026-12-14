"""Show trial embeddings, condition means, and balanced outcome means for one unit."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.single_neuron_outcome_umap import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/single_neuron_outcome_umap.yaml')
    parser.add_argument('--unit-id', type=int)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.unit_id is not None:
        cfg.unit_id = args.unit_id
    run(cfg)
