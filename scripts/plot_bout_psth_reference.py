"""Order cached striatal PSTHs by their similarity to a reference neuron."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.bout_psth_reference import run, extend_window
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-id',type=int,default=598)
    parser.add_argument('--after-s',type=float,choices=[1,3],default=1)
    args=parser.parse_args()
    cfg = OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml')
    if args.after_s != 1:
        cfg = extend_window(cfg,args.after_s)
    run(cfg,args.reference_id)
