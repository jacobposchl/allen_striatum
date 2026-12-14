"""Extract regular NuCLR cue-window embeddings and plot matched trial UMAPs."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_cue_trial_umap.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', help='Defaults to cue_trial_umap/dec10 inside the training run')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.checkpoint = str(Path(args.checkpoint).resolve(strict=True))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)

    from src.common.checkpoints import checkpoint_run_dir
    from src.experiments.tuning.nuclr_cue_trial_umap import run

    cfg.output = str(Path(args.output) if args.output else
                     checkpoint_run_dir(cfg.checkpoint) / 'cue_trial_umap/dec10')
    run(cfg)
