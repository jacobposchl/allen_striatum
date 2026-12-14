import numpy as np
import pandas as pd
from src.experiments.responses.dunl_shape_trial_overlays import recent_outcome_fractions


def test_history_excludes_current_and_preserves_missing():
    trials=pd.DataFrame({'source_trial_row':[0,1,2,3,4,6,7],
        'condition':['Reward','Omission','No response','Reward','Excluded','Reward','Omission']})
    result=recent_outcome_fractions(trials,3).set_index('source_trial_row')
    columns=['past_reward_fraction','past_omission_fraction','past_no_response_fraction']
    np.testing.assert_allclose(result.loc[3,columns].to_numpy(float),[1/3,1/3,1/3])
    # The current excluded outcome does not contaminate preceding outcomes.
    np.testing.assert_allclose(result.loc[4,columns].to_numpy(float),[1/3,1/3,1/3])
    assert not result.loc[[0,1,2,6,7],'history_complete'].any()
    assert result.loc[[0,1,2,6,7],columns].isna().all().all()


def test_current_outcome_cannot_change_its_history():
    trials=pd.DataFrame({'source_trial_row':range(5),'condition':['Reward']*5})
    before=recent_outcome_fractions(trials,3)
    trials.loc[3,'condition']='No response'
    after=recent_outcome_fractions(trials,3)
    pd.testing.assert_series_equal(before.iloc[3],after.iloc[3])
    assert after.loc[4,'past_no_response_fraction']==1/3
