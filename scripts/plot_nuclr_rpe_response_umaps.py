"""Color saved NuCLR UMAPs by observed positive-minus-negative RPE responses."""
import argparse
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_rpe_response_decoder.yaml')
    parser.add_argument('--color-percentile', type=float, default=98,
                        help='Shared symmetric color limit from absolute response differences')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.nuclr_rpe_response_decoder_plot import plot_umaps
    plot_umaps(OmegaConf.load(args.config), args.color_percentile)
