"""Compare epoch-10 Ward clusters' outcome and fitted prediction-error responses."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_cluster_rpe.yaml')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.embeddings.cluster_rpe import run
    run(OmegaConf.load(args.config), summarize_only=args.summarize_only)
