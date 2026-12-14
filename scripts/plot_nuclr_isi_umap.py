"""Color the saved 2D session/rate residual UMAP by ISI CV and CV2."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session_diagnostic',type=Path)
    parser.add_argument('feature_screen',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    from src.embeddings.pc_feature_screen import plot_isi_umap
    plot_isi_umap(args.session_diagnostic,args.feature_screen,args.output)
