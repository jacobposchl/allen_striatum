"""Compare local-trial-group bout responses in shared embedding-axis order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.bout_response_change import run
    run(OmegaConf.load('src/configs/bout_response_change.yaml'))
