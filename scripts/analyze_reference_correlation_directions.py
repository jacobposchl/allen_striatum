"""Find linear embedding directions associated with reference PSTH correlation."""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    cfg = OmegaConf.load('src/configs/reference_correlation_directions.yaml')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.tuning.reference_correlation_directions import run
    run(cfg)
