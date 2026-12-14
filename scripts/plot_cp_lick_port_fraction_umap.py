"""Color the saved CP joint UMAP by left-versus-right bout lick fraction."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs/latent_maps'))
    args=parser.parse_args()
    from src.experiments.reconstruction.cp_lick_port_fraction_umap import run
    run(args.source)
