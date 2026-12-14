import numpy as np
import pandas as pd
from src.experiments.responses.dunl_shape_biology import behavioral_labels, residualized_outcome


def test_omission_excludes_no_response_and_invalid_outcome():
    trials=pd.DataFrame(dict(animal_response=[0,1,2,0,0],rewarded=[1,0,0,-1,1],
        outcome_time=[1,1,np.nan,1,8],goCue_start_time=[0]*5,stop_time=[10]*5,
        auto_waterL=[0]*5,auto_waterR=[0]*5,reward_outcome_time=[1,1,np.nan,1,8],
        reward_probabilityL=[.5]*5,reward_probabilityR=[.5]*5))
    assert behavioral_labels(trials).condition.tolist()==['Reward','Omission','No response','Excluded','Excluded']


def test_outcome_slope_removes_block_confound_and_preserves_within_effect():
    reward=np.array([0,1,1,1,0,0,0,1.])[:,None]
    strata=np.array([0,0,0,0,1,1,1,1])
    block=(strata==0).astype(float)[None]
    mask=np.ones((1,8))
    np.testing.assert_allclose(residualized_outcome(block,mask,reward,strata),0,atol=1e-12)
    np.testing.assert_allclose(residualized_outcome(block+.3*reward.T,mask,reward,strata),.3,atol=1e-12)


def test_full_curve_contrast_matches_known_effect():
    from src.experiments.responses.dunl_shape_biology import full_curve_statistics
    reward=np.array([0,1,1,1,0,0,0,1.])[:,None]
    strata=np.array([0,0,0,0,1,1,1,1])
    baseline=(strata==0).astype(float)[None,:,None]
    curve=baseline+reward[None]*np.array([.3,.4])[None,None,:]
    result=full_curve_statistics(curve,np.ones((1,8)),reward,strata)
    np.testing.assert_allclose(result,np.sqrt((.3**2+.4**2)/2))
