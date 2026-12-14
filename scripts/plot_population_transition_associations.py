"""Color saved neuron/population association scatterplots by region and cell type."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.population_timing_transition_plot import plot_association

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials/transition_sequences/population_comparison')
    args=parser.parse_args()
    source=Path(args.source)
    associations=pd.read_csv(source/'neuron_population_associations.csv')
    units=pd.read_csv(source.parent/'neuron_clusters.csv')
    enriched=associations.merge(units[['id','ccf_acronym','label']],left_on='unit_id',right_on='id',how='left',validate='many_to_one',sort=False)
    pd.testing.assert_frame_equal(associations,enriched[associations.columns])
    for field in ['ccf_acronym','label']:
        plot_association(source,enriched,color_by=field)
        print(enriched.dropna(subset=['raw_r','condition_adjusted_r']).groupby(['event',field]).size().to_string())
