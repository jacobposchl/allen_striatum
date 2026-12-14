"""Map one session's dynamic population states with time, choice, and reward colors."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dynamic_latent_umap.yaml')
    parser.add_argument('--refine-from', type=Path, help='Saved UMAP directory: add rate coloring and refit valid trials')
    parser.add_argument('--output', type=Path, help='Output directory for --refine-from')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    if args.refine_from:
        if args.overrides:
            parser.error('--refine-from uses the saved settings without overrides')
        cfg = OmegaConf.load(args.refine_from / 'config.yaml')
    else:
        if args.output:
            parser.error('Use output=... for a new UMAP, or --output with --refine-from')
        cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.forecasting.dynamic_umap import run, refine_maps
    if args.refine_from:
        refine_maps(args.refine_from, args.output)
    else:
        run(cfg)


if __name__ == '__main__':
    main()
