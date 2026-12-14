"""Plot per-family PCA and paired onset/offset shapes along leading PCs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_response_family_pca import run_onset_offset

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_onset_offset_maps.yaml')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--compare-axes', action='store_true', help='Compare left/right PCs on matched neurons.')
    modes.add_argument('--compare-outcomes', action='store_true', help='Compare pooled reward and omission PCs.')
    modes.add_argument('--outcome-shapes', action='store_true', help='Plot baseline-relative observed Hz grouped by outcome PC1–4 scores.')
    modes.add_argument('--group-composition', action='store_true', help='Plot region and cell-type composition of the saved PC-score groups.')
    args = parser.parse_args()
    if args.group_composition:
        from src.experiments.tuning.bout_pca_axis_similarity import plot_group_composition
        plot_group_composition(OmegaConf.load(resolve(args.config)))
    elif args.compare_outcomes or args.outcome_shapes:
        from src.experiments.tuning.bout_pca_axis_similarity import compare_outcomes
        compare_outcomes(OmegaConf.load(resolve(args.config)), shapes=args.outcome_shapes)
    elif args.compare_axes:
        from src.experiments.tuning.bout_pca_axis_similarity import run
        run(OmegaConf.load(resolve(args.config)))
    else:
        run_onset_offset(OmegaConf.load(resolve(args.config)))
