"""Plot learned neuron embeddings colored by lick-timing clusters."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/lick_cluster_embedding_umap.yaml')
    parser.add_argument('--color', choices=['cluster', 'trial-cluster', 'recording-time', 'cluster-time', 'pooled-cluster-time', 'pooled-firing-rate', 'mean-lag', 'local-lag', 'peak-association', 'firing-rate-slope'], default='cluster')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = str(cfg.cpu_threads)
    from src.experiments.tuning.lick_cluster_embedding_umap import run, plot_mean_lag
    if args.color == 'firing-rate-slope':
        from src.experiments.tuning.trial_embedding_diagnostics import plot_rate_slope
        plot_rate_slope(cfg)
    elif args.color == 'pooled-firing-rate':
        from src.experiments.tuning.pooled_trial_embedding_umap import plot_firing_rate
        plot_firing_rate(cfg)
    elif args.color == 'pooled-cluster-time':
        from src.experiments.tuning.pooled_trial_embedding_umap import run as run_pooled
        run_pooled(cfg)
    elif args.color == 'cluster-time':
        from src.experiments.tuning.lick_trial_embedding_umap import plot_cluster_time
        plot_cluster_time(cfg)
    elif args.color == 'recording-time':
        from src.experiments.tuning.lick_trial_embedding_umap import plot_recording_time
        plot_recording_time(cfg)
    elif args.color == 'trial-cluster':
        from src.experiments.tuning.lick_trial_embedding_umap import plot_clusters
        plot_clusters(cfg)
    elif args.color == 'peak-association':
        from src.experiments.tuning.lick_trial_embedding_umap import plot_peak_association
        plot_peak_association(cfg)
    elif args.color == 'local-lag':
        from src.experiments.tuning.lick_trial_embedding_umap import run as run_trials
        run_trials(cfg)
    elif args.color == 'mean-lag':
        plot_mean_lag(cfg)
    else:
        run(cfg)


if __name__ == '__main__':
    main()
