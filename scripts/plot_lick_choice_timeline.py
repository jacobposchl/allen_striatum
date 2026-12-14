"""Compare reward and omission lick-lag profiles side by side for each choice."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/lick_context_tuning.yaml')
    parser.add_argument('--unit', type=int, default=159)
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    from omegaconf import OmegaConf
    from src.data.io import require_compute
    from src.data.recording import Recording
    from src.data.task import audit_trials
    from src.experiments.tuning.lick_context_tuning_plot import plot_choice_outcome_grid

    require_compute()
    cfg = OmegaConf.load(args.config)
    output = Path(cfg.output)
    saved = OmegaConf.load(output / 'config.yaml')
    with Recording(cfg.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Trial recording differs from saved tuning profiles')
        trials, _ = audit_trials(recording)
        bounds = recording.intervals('behavior') - float(recording.info['origin_s'])
    trials = trials.loc[trials.usable & trials.animal_response.isin([0, 1])].copy()
    if trials.choice_time.isna().any():
        raise ValueError('Valid choices require measured choice times')
    units = pd.read_csv(output / 'selected_units.csv')
    with np.load(output / 'cache/profiles.npz') as cache:
        plot_choice_outcome_grid(output, trials, units, cache, bounds, args.unit)


if __name__ == '__main__':
    main()
