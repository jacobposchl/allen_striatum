"""Color the existing four trial UMAPs by the pooled embedding direction."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.shared_direction_umap import run
    run(OmegaConf.load('src/configs/reference_correlation_directions.yaml'))
