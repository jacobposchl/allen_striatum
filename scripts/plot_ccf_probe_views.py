"""View recorded unit locations inside Allen CCF meshes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.ccf_probe_views import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('src/configs/ccf_probe_views.yaml'))
    run(OmegaConf.load(parser.parse_args().config))
