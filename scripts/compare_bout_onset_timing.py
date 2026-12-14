"""Compare bout-onset timing groups with the all-lick analysis."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.bout_onset_comparison import run
    run(OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml'),
        OmegaConf.load('src/configs/lick_timing_clusters_5min.yaml'))
