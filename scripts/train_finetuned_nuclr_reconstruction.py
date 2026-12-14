"""Fine-tune full-session nuCLR neuron means with shared reconstruction geometry."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/finetuned_nuclr_reconstruction.yaml')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.finetune_train import run
    run(cfg, smoke=args.smoke)
