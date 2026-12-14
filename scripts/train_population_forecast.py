"""Train the forecasting pilot or rerun its held-out diagnostics."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/population_forecast_all_sessions.yaml')
    parser.add_argument('--evaluate-only', type=Path, metavar='RUN_DIRECTORY')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    if args.evaluate_only:
        if args.overrides or args.train_only:
            parser.error('Evaluation uses the saved run configuration without overrides')
        from src.experiments.forecasting.evaluate import load_and_evaluate
        load_and_evaluate(args.evaluate_only)
    else:
        from src.experiments.forecasting.train import run
        cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
        run(cfg, evaluate=not args.train_only)


if __name__ == '__main__':
    main()
