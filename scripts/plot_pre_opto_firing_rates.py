"""Plot cached pre-optotagging firing rates with a separate log color scale per session."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.pre_opto_rate_stability import plot_cached_rates
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pre_opto_firing_rates_log.yaml')
    parser.add_argument('--compare-filters', action='store_true', help='Compare default QC on/off and SUA versus SUA+MUA.')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.compare_filters:
        from src.experiments.tuning.smoothed_recording_firing_rates import run_filter_comparison
        run_filter_comparison(cfg)
    elif cfg.get('smoothing_minutes'):
        from src.experiments.tuning.smoothed_recording_firing_rates import run
        run(cfg)
    else:
        plot_cached_rates(cfg)
