"""Order lick-lag heatmap rows by learned neuron embedding similarity."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.embedding_ordered_lick_timing import run
    run(OmegaConf.load('src/configs/lick_cluster_embedding_umap.yaml'))
