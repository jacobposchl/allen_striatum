"""Display green-only near-offset timing bands for the current outcome zoom."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.green_peak_timing import run, run_average_comparison
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials/pooled_trials/by_outcome')
    parser.add_argument('--averages', nargs='+', type=int)
    parser.add_argument('--pool-outcomes', action='store_true')
    parser.add_argument('--events', nargs='+', choices=['onset', 'offset'], default=['offset'])
    parser.add_argument('--minutes', nargs=2, type=float, default=(30., 40.), metavar=('START', 'STOP'))
    args=parser.parse_args()
    if args.minutes[0] >= args.minutes[1]:
        parser.error('--minutes requires START < STOP')
    if args.pool_outcomes and not args.averages:
        parser.error('--pool-outcomes requires --averages')
    if args.events != ['offset'] and not args.averages:
        parser.error('--events requires --averages')
    if args.averages:
        for event in args.events:
            run_average_comparison(args.source, args.averages, minute_range=args.minutes,
                                   pool_outcomes=args.pool_outcomes, event=event)
    else:
        run(args.source, minute_range=args.minutes)
