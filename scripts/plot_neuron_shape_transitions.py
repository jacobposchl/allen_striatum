"""Plot a neuron's saved response-shape assignments over trial order."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', type=Path, default=Path(
        'results/experiments/trial_reconstruction/'
        'activity_only_trial_global_neighbors_cp_acb_50epochs/'
        'temporal_joint_similarity/reconstructed_shape_groups'))
    parser.add_argument('--session', default='2024-12-12')
    parser.add_argument('--unit', type=int, default=172)
    args = parser.parse_args()
    from src.experiments.reconstruction.neuron_shape_transitions import run
    run(args.groups, args.session, args.unit)
