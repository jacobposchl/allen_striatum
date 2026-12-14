"""Plot recorded probe sites, terminal-site selection, and available CCF labels."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.probe_site_anatomy import run

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/probe_site_anatomy.yaml')
    args=parser.parse_args()
    run(OmegaConf.load(args.config))
