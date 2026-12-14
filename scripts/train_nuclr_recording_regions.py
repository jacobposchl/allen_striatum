"""Pretrain original NuCLR, then plot recording-mean embeddings by anatomy."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pretrain_all_recordings')
    parser.add_argument('overrides', nargs='*', help='Hydra key=value overrides')
    args = parser.parse_args()

    from src.cli import load_config, require_compute
    cfg = load_config('pretrain', args.overrides, args.config)
    require_compute('pretrain', cfg)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)

    from omegaconf import OmegaConf
    import torch
    from src.training.trainer import NuCLRTrainer
    from src.embeddings.recording_regions import run

    trainer = NuCLRTrainer(cfg)
    output = trainer.output_dir
    summary = trainer.train()
    del trainer
    torch.cuda.empty_cache()
    plot_cfg = OmegaConf.create(dict(
        recording_root=cfg.data.root, checkpoint=summary['selected_checkpoint'],
        output=str(output / 'region_umap'), sorting=list(cfg.data.sorting),
        domain=cfg.data.domain, buffer_s=cfg.data.buffer_s,
        batch_size=cfg.region_umap.batch_size, cpu_threads=cfg.cpu_threads,
        device=cfg.device, seed=cfg.seed, neighbors=cfg.region_umap.neighbors,
        min_dist=cfg.region_umap.min_dist,
    ))
    run(plot_cfg)
    print(f'Completed training and UMAP gallery: {output / "region_umap" / "index.html"}', flush=True)
