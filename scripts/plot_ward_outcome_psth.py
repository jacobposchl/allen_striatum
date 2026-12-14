"""Plot rewarded and omission trial averages in the saved neuron Ward order."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.embeddings.ward_outcome_psth import replot_rate_regressed, run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('src/configs/ward_outcome_psth.yaml'))
    parser.add_argument('--rate-regressed', action='store_true', help='Reorder cached trial averages using residual Ward clustering')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.rate_regressed:
        replot_rate_regressed(cfg.analysis_folder)
    else:
        run(cfg)
