"""Check forecasting-state geometry against the previous run on held-out windows."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('results/experiments/population_forecast/all_sessions_sua_mua_1s_200ms_geometry_10epochs'))
    parser.add_argument('--windows', type=int, default=80)
    args = parser.parse_args()
    if args.windows < 3:
        parser.error('At least three windows are required')
    from src.experiments.forecasting.geometry_audit import run
    run(args.run, args.windows)


if __name__ == '__main__':
    main()
