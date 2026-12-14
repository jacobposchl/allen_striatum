"""Plot anatomical and cell-type distributions across saved contrastive groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_selected8/hybrid_contrastive_60epochs/epoch_maps')
    parser.add_argument('--epoch', type=int, default=60)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.responses.dunl_contrastive_composition import run
    run(OmegaConf.create(dict(source=args.source, epoch=args.epoch,
        output=args.output or str(Path(args.source)/f'composition_epoch_{args.epoch:03d}'))))
