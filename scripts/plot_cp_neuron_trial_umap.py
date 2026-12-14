"""Show CP neuron–trial points in the saved non-repulsion joint UMAP."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from omegaconf import OmegaConf
from src.experiments.reconstruction.cp_neuron_trial_plot import plot_cp_trials


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs/latent_maps')
    args = parser.parse_args()
    source = Path(args.source)
    frame = pd.read_csv(source / 'joint_coordinates.csv')
    frame = frame.loc[frame.region.eq('CP')].copy()
    if frame.empty or frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected unique CP neuron–trial points.')
    sizes = frame.groupby('unit_id').stored_trial_index.nunique()
    if not sizes.eq(frame.stored_trial_index.nunique()).all():
        raise ValueError('Incomplete trial coverage for some CP neurons.')
    output = source / 'cp_neuron_trial_umap'
    output.mkdir(exist_ok=True)
    cfg = OmegaConf.load(source / 'config.yaml')
    plot_cp_trials(frame, output / 'joint_cp_umap.png', seed=int(cfg.seed))
    print(f'{len(frame):,} points: {len(sizes)} neurons × {frame.stored_trial_index.nunique()} trials')
    print(frame.drop_duplicates('unit_id').cell_type.value_counts().to_string())
    print((output / 'joint_cp_umap.png').resolve())
