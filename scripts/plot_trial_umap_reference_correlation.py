"""Color saved trial UMAPs using matched bout-PSTH reference correlations."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.trial_umap_reference_correlation import run
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-s', type=int, choices=[1,3], default=1)
    args = parser.parse_args()
    psth_cfg = OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml')
    if args.after_s != 1:
        psth_cfg.output = str(Path(psth_cfg.output)/f'psth_minus1_to_plus{args.after_s}s')
    run(OmegaConf.load('src/configs/lick_cluster_embedding_umap.yaml'),psth_cfg)
