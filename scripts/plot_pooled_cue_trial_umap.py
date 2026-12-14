"""Pool cue-centered dynamic trial embeddings from the checkpoint's eligible sessions."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pooled_cue_trial_umap.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--color-by-identity', action='store_true',
                        help='Recolor saved coordinates by session/animal without extracting or fitting again')
    mode.add_argument('--rate-and-anatomy', action='store_true',
                      help='Recolor saved coordinates by firing rate and summarize CP/ACB proportions')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.forecasting.pooled_cue_trial_umap import plot_identity, run
    if args.rate_and_anatomy:
        from src.experiments.forecasting.pooled_rate_anatomy import run as analyze_rates
        analyze_rates(cfg.output)
    elif args.color_by_identity:
        plot_identity(cfg.output)
    else:
        run(cfg)


if __name__ == '__main__':
    main()
