"""Plot unsmoothed bout-onset responses ordered by response-shape similarity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.bout_onset_shape_psth import run, plot_finite_drift


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_onset_shape_psth.yaml')
    parser.add_argument('--finite-drift', action='store_true',
                        help='Filter the cached clean figure to finite drift_ptp and default_qc == True.')
    parser.add_argument('--baseline-relative', action='store_true',
                        help='Plot baseline-subtracted Hz for neurons with finite drift_ptp and default_qc == True.')
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    cfg.baseline_relative = args.baseline_relative
    (plot_finite_drift if args.finite_drift or args.baseline_relative else run)(cfg)
