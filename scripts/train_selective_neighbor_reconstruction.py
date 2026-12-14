"""Train selective-neighbor reconstruction with both encoders randomly initialized."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/selective_neighbor_scratch.yaml')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', help='Production checkpoint to continue; preserve training settings')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    if args.resume:
        import torch
        settings = torch.load(args.resume, map_location='cpu', weights_only=False)['config']
        cfg = OmegaConf.create(settings)
    else:
        cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.selective_train import run
    run(cfg, smoke=args.smoke, resume=args.resume)
