"""Plot one population-PSTH unit with chronological trials on the vertical axis."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/experiments/responses/configs/population_psth.yaml')
    parser.add_argument('--unit', type=int, default=344)
    parser.add_argument('--output', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/cue_unit344_trials')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.responses.single_unit_psth import run
    run(OmegaConf.load(args.config), args.unit, Path(args.output))


if __name__ == '__main__':
    main()
