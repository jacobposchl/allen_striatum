"""Screen observed neuron features against residual PCs and color UMAP by CP/ACB."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('components',type=Path)
    parser.add_argument('identity_analysis',type=Path)
    parser.add_argument('data_root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
        os.environ[name]='4'
    from src.embeddings.pc_feature_screen import run
    run(args.components,args.identity_analysis,args.data_root,args.output)
