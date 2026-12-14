"""Project existing embedding clusters onto the anatomy of all model recordings."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.embedding_cluster_anatomy import run, plot_sessions

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/embedding_cluster_anatomy.yaml')
    parser.add_argument('--color-by-session',action='store_true',help='Plot one anatomical panel from the saved neuron table')
    args=parser.parse_args()
    cfg=OmegaConf.load(args.config)
    if args.color_by_session:
        plot_sessions(cfg)
    else:
        run(cfg)
