"""Project another recording onto the fixed December 10 response axis."""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    cfg=OmegaConf.load('src/configs/shared_direction_transfer_apr09.yaml')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[name]=str(cfg.cpu_threads)
    from src.experiments.tuning.shared_direction_transfer import run
    run(cfg)
