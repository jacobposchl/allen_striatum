"""Plot firing rates and Ward-ordered cosine distances from saved pilot outputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis_folder', type=Path)
    parser.add_argument('--rate-regressed', action='store_true', help='Use saved log-rate-regressed embeddings')
    parser.add_argument('--all-sessions', action='store_true', help='Include all sessions and annotate animal/session identity')
    args = parser.parse_args()
    from src.embeddings.identity_geometry import run
    run(args.analysis_folder, rate_regressed=args.rate_regressed, all_sessions=args.all_sessions)
