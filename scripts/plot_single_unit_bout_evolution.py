"""Plot condition-specific bout-response heatmaps for one unit or a four-unit composite."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.single_unit_bout_evolution import run, plot_combined


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/single_unit_bout_evolution.yaml')
    parser.add_argument('--units', type=int, nargs=4, help='Four unit IDs for a combined figure')
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    if args.units is None:
        run(cfg)
    else:
        if len(set(args.units)) != 4:
            parser.error('--units requires four distinct IDs')
        parent = resolve(cfg.output).parent
        results = []
        for unit_id in args.units:
            current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            current.unit_id = unit_id
            current.output = str(parent / f'unit{unit_id}_bout_response_evolution')
            results.append(run(current))
        unit_names = '_'.join(map(str, args.units))
        path = parent / f'units_{unit_names}_bout_response_evolution.png'
        print(plot_combined(cfg, results, path))
