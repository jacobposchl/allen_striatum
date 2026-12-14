"""Show fixed functional response groups' firing shapes and neuron composition."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/response_group_profiles.yaml')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--response-only', action='store_true',
                        help='Update only the condition-response plot and table from saved neuron profiles')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.response_group_profiles import run
    run(OmegaConf.load(args.config), args.plot_only, args.response_only)
