"""Compare per-neuron distance/firing rankings and their stability across epochs."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_firing_rank_agreement.yaml')
    parser.add_argument('--plot-only', action='store_true', help='Redraw figures from saved per-neuron scores')
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '4'
    from omegaconf import OmegaConf
    from src.embeddings.firing_rank_agreement import plot, rank_stability, run
    cfg = OmegaConf.load(args.config)
    if args.plot_only:
        import pandas as pd
        output = Path(cfg.output)
        scores = pd.read_csv(output/'neuron_spearman_scores.csv')
        wide, stability = rank_stability(scores, list(cfg.epochs))
        plot(scores, wide, stability, cfg, output)
        print(f'Redrew figures in {output}')
    else:
        run(cfg)
