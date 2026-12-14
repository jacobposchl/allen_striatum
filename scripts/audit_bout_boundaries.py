"""Check population peak-timing maps against source lick and spike timestamps."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.experiments.tuning.bout_boundary_audit import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/bout_event_peak_timing_5trials.yaml')
    parser.add_argument('--source-timestamps',required=True,
                        help='NPZ containing original NWB left/right contacts, unit_ids, spikes and spike_index')
    args=parser.parse_args()
    require_compute()
    run(OmegaConf.load(resolve(args.config)),resolve(args.source_timestamps))
