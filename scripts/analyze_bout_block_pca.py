"""Fit family-specific PCAs to non-overlapping trial blocks and annotate scores."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_block_pca import run, variance_components

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_block_pca.yaml')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--variance-components', action='store_true',
                        help='Decompose cached PCA variance within and between neurons without refitting.')
    modes.add_argument('--within-neuron', action='store_true',
                       help='Fit neuron-centered PCA and plot observed responses and trajectories.')
    modes.add_argument('--compare-bin-ms', type=float,
                       help='Rebin cached response vectors and compare within-neuron PCA variance.')
    modes.add_argument('--plot-bin-ms', type=float,
                       help='Plot responses and trajectories using an already-fitted rebinned PCA.')
    modes.add_argument('--pc1-lines-bin-ms', type=float,
                       help='Plot saved left-reward PC1 trajectories as one line per neuron.')
    modes.add_argument('--pc1-context-bin-ms', type=float,
                       help='Plot mean left-reward PC1 with SD, reward probability, speed, and population firing rate.')
    modes.add_argument('--pc1-cluster-context-bin-ms', type=float,
                       help='Plot context for the left-reward hierarchical branch nearest 50 neurons.')
    modes.add_argument('--pc1-cluster-responses-bin-ms', type=float,
                       help='Plot paired observed low/high PC1 response shapes for the selected left-reward group.')
    modes.add_argument('--pc1-cluster-epochs-bin-ms', type=float,
                       help='Plot selected neurons across five chronological, non-overlapping trial groups.')
    modes.add_argument('--pc1-cluster-epoch-overlay-bin-ms', type=float,
                       help='Overlay the five trial-group responses in onset/offset columns for each selected neuron.')
    modes.add_argument('--outcome-slide-bin-ms', type=float,
                       help='Refit reward/omission within-neuron PCAs and plot trajectories, PC scatter, and paired responses.')
    modes.add_argument('--outcome-pc1-associations-bin-ms', type=float,
                       help='Measure within-neuron associations of saved outcome PC1 scores with rates and behavior.')
    modes.add_argument('--pc1-correlations-bin-ms', type=float,
                       help='Compare left-reward PC1 correlations for sliding windows and non-overlapping blocks.')
    modes.add_argument('--pc-tail-bin-ms', type=float,
                       help='Plot paired within-neuron low/high response means and standard deviations on PCs 1–10.')
    modes.add_argument('--umap-bin-ms', type=float,
                       help='Embed the cached within-neuron response vectors separately for each trial family.')
    modes.add_argument('--umap-annotations-bin-ms', type=float,
                       help='Recolor the saved family UMAPs by time, anatomy, cell type, firing rate, and reward probability.')
    args = parser.parse_args()
    cfg = OmegaConf.load(resolve(args.config))
    if args.outcome_pc1_associations_bin_ms is not None:
        from src.experiments.tuning.bout_outcome_pc_associations import run
        run(cfg, args.outcome_pc1_associations_bin_ms)
    elif args.outcome_slide_bin_ms is not None:
        from src.experiments.tuning.bout_outcome_within_pca import run
        run(cfg, args.outcome_slide_bin_ms)
    elif args.pc1_cluster_epoch_overlay_bin_ms is not None:
        from src.experiments.tuning.bout_neuron_epoch_responses import plot_epoch_overlay
        plot_epoch_overlay(cfg, args.pc1_cluster_epoch_overlay_bin_ms)
    elif args.pc1_cluster_epochs_bin_ms is not None:
        from src.experiments.tuning.bout_neuron_epoch_responses import run
        run(cfg, args.pc1_cluster_epochs_bin_ms)
    elif args.pc1_cluster_responses_bin_ms is not None:
        from src.experiments.tuning.bout_pc1_context import plot_paired_responses
        plot_paired_responses(cfg, args.pc1_cluster_responses_bin_ms)
    elif args.pc1_cluster_context_bin_ms is not None:
        from src.experiments.tuning.bout_pc1_context import run
        run(cfg, args.pc1_cluster_context_bin_ms, cluster_target_neurons=50)
    elif args.pc1_correlations_bin_ms is not None:
        from src.experiments.tuning.bout_pc1_correlations import run
        run(cfg, args.pc1_correlations_bin_ms)
    elif args.pc1_context_bin_ms is not None:
        from src.experiments.tuning.bout_pc1_context import run
        run(cfg, args.pc1_context_bin_ms)
    elif args.pc1_lines_bin_ms is not None:
        from src.experiments.tuning.bout_within_neuron_pca import plot_pc1_lines
        plot_pc1_lines(cfg, args.pc1_lines_bin_ms)
    elif args.umap_annotations_bin_ms is not None:
        from src.experiments.tuning.bout_block_umap import plot_annotations
        plot_annotations(cfg, args.umap_annotations_bin_ms)
    elif args.umap_bin_ms is not None:
        from src.experiments.tuning.bout_block_umap import run
        run(cfg, args.umap_bin_ms)
    elif args.pc_tail_bin_ms is not None:
        from src.experiments.tuning.bout_within_neuron_pca import plot_pc_tail_responses
        plot_pc_tail_responses(cfg, args.pc_tail_bin_ms)
    elif args.plot_bin_ms is not None:
        from src.experiments.tuning.bout_within_neuron_pca import run as run_within
        run_within(cfg, bin_size_ms=args.plot_bin_ms)
    elif args.compare_bin_ms is not None:
        from src.experiments.tuning.bout_within_neuron_pca import compare_temporal_bins
        compare_temporal_bins(cfg, args.compare_bin_ms)
    elif args.within_neuron:
        from src.experiments.tuning.bout_within_neuron_pca import run as run_within
        run_within(cfg)
    else:
        (variance_components if args.variance_components else run)(cfg)
