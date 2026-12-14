"""Train learned neuron identities and population trial latents on one recording."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/learned_neuron_dec10.yaml')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue output/checkpoint.pt to the total epoch target')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.learned_train import run
    run(cfg, smoke=args.smoke, resume=args.resume)


if __name__ == '__main__':
    main()
