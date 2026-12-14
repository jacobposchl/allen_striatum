"""Identify neurons and family distinctions used by frozen-template task readouts."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/template_decoder_contributions.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    decoding = OmegaConf.load(cfg.decoding_config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(decoding.cpu_threads)
    from src.experiments.reconstruction.template_decoder_contributions import run
    run(cfg, decoding)
