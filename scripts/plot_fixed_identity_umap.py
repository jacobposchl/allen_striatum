"""Plot pooled and per-session UMAPs of exported fixed-identity dynamic states."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/fixed_identity_umap.yaml')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--task-colors', action='store_true',
                       help='Recolor saved UMAP coordinates by trial choice and outcome')
    modes.add_argument('--trial-only', action='store_true',
                       help='Refit UMAP using only states during valid choice/outcome trials')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    if cfg.get('exclude_session_dates') and not args.trial_only:
        parser.error('exclude_session_dates currently applies to --trial-only')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    if args.trial_only:
        from src.experiments.forecasting.fixed_identity_trial_umap import run
    elif args.task_colors:
        from src.experiments.forecasting.fixed_identity_task_umap import run
    else:
        from src.experiments.forecasting.fixed_identity_umap import run
    run(cfg)


if __name__ == '__main__':
    main()
