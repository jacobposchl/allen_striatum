"""Train the opt-in NuCLR model with observed lick-bout onset/offset channels."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='nuclr_bout_events')
    parser.add_argument('overrides', nargs='*', help='Hydra key=value overrides')
    args = parser.parse_args()

    from src.cli import load_config, require_compute
    cfg = load_config('pretrain', args.overrides, args.config)
    require_compute('pretrain', cfg)
    if not cfg.model.get('use_bout_events', False):
        parser.error('This runner requires model.use_bout_events=true')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)

    from src.training.trainer import NuCLRTrainer
    NuCLRTrainer(cfg).train()
