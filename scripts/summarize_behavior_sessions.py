"""Summarize observed behavior and saved model performance for all sessions."""
import argparse
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/experiments/nuclr_new_sessions_cp_acb_20s_dropout50/2026-11-06/214648_562359/behavior_drift_sua_mua_10epochs/cluster_rpe_epoch10')
    parser.add_argument('--output',default='results/behavior_session_summary')
    args=parser.parse_args()
    from src.experiments.tuning.behavior_session_summary import run
    run(args.source,args.output)
