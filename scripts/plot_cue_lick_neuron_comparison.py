"""Plot neuron 598 beside licking with exactly matched cue-aligned trials."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.cue_lick_trials import plot_neuron_comparison
    plot_neuron_comparison(OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml'))
