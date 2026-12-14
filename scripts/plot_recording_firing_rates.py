"""Plot each neuron's whole-recording firing rate in fixed-duration bins."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.recording_firing_rates import run, run_sessions, run_all_recordings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/recording_firing_rates.yaml')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if cfg.get('ccf_coordinates', False):
        from src.experiments.tuning.recording_firing_rate_coordinates import run as run_coordinates
        run_coordinates(cfg)
    elif cfg.get('all_recordings', False):
        run_all_recordings(cfg)
    else:
        (run_sessions if 'sessions' in cfg else run)(cfg)
