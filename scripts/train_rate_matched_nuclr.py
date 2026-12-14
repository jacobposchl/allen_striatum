"""Train nuCLR with original inputs and soft rate-matched negative weighting."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pretrain_rate_matched_negatives')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    from src.cli import load_config, require_compute
    cfg = load_config('pretrain', args.overrides, args.config)
    require_compute('pretrain', cfg)
    if cfg.model.get('rate_compression_power', 0) or cfg.loss.get('negative_rate_bandwidth') is None:
        parser.error('This runner requires rate-matched negatives and uncompressed inputs')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.training.trainer import NuCLRTrainer
    NuCLRTrainer(cfg).train()
