"""Compare frozen nuCLR retrieval against identical similar-rate distractors."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline_checkpoint', type=Path)
    parser.add_argument('matched_checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = '4'
    from src.embeddings.rate_matched_retrieval import run
    run(args.baseline_checkpoint, args.matched_checkpoint, args.output)
