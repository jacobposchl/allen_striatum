"""Compare trial-modulation correlations between the two December 10 models."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_glm_reconstruction_benchmark.yaml')
    parser.add_argument('--repulsion-source', default='results/experiments/trial_reconstruction/dec10_learned_static_repulsion_validation_100epochs')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.repulsion_modulation_comparison import run
    output = args.output or str(Path(args.repulsion_source) / 'trial_modulation_comparison')
    run(OmegaConf.load(args.config), args.repulsion_source, output)
