"""Show licking and neuron 598 aligned to the first post-cue bout's offset."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.bout_offset_trials import run
    run(OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml'))
