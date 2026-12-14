"""Plot spike-count distributions and candidate neuron–trial inclusion thresholds."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_glm_reconstruction_benchmark.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.spike_count_distributions import run
    run(OmegaConf.load(args.config))
