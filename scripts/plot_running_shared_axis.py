"""Plot running onset/offset responses in the fixed licking-derived neuron order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.running_shared_axis import run
    run(OmegaConf.load('src/configs/running_shared_axis.yaml'))
