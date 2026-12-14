"""Plot cue-aligned CP/ACB responses with default QC and finite drift_PTP."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/population_psth_dec10_filtered.yaml')
    parser.add_argument('--split-conditions', action='store_true')
    parser.add_argument('--order-by-shape', action='store_true')
    parser.add_argument('--combine', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.responses.filtered_population_psth import run
    cfg = OmegaConf.load(args.config)
    if args.split_conditions or args.order_by_shape or args.combine:
        cfg.split_conditions = True
        cfg.output = str(Path(cfg.output) / 'choice_outcome')
    if args.order_by_shape:
        cfg.row_order = 'response_shape'
        cfg.output = str(Path(cfg.output) / 'shape_order')
    cfg.combine = args.combine
    run(cfg)
