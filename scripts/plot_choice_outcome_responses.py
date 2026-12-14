"""Regenerate the December 10 response heatmap by choice and outcome."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.responses.choice_outcome_psth import run, plot_cached_zscores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="src/configs/choice_outcome_psth.yaml")
    parser.add_argument("--zscore", action="store_true",
                        help="Plot row z-scores with linear and signed-log scales from saved responses")
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    if args.zscore:
        plot_cached_zscores(cfg)
    else:
        run(cfg)
