"""View the original transition clusters in trial embeddings and sequence PCA/UMAP."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.transition_embedding_views import run

if __name__ == '__main__':
    root = 'results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=root + '/transition_sequences')
    parser.add_argument('--embeddings', default='results/experiments/nuclr_3p5s_pilot/2026-10-27/165245_698434/contrastive_only_10epochs/cue_trial_umap/dec10')
    parser.add_argument('--pooled', default=root + '/pairwise_correlations/pooled_peak_embedding_geometry')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    run(args.source, args.embeddings, args.pooled, args.output)
