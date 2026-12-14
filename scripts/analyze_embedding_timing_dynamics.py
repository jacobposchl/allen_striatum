"""Compare peak-timing coupling with trial-by-trial changes in NuCLR embeddings."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import require_compute,resolve
from src.experiments.tuning.embedding_timing_dynamics import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/embedding_timing_dynamics.yaml')
    args=parser.parse_args();require_compute();run(OmegaConf.load(resolve(args.config)))
