"""Check masked circular correlations and conservative null-tail convolution."""
import itertools
import numpy as np
from src.experiments.tuning.bout_peak_pairwise import shifted_pair_correlations,combined_shift_tail


def test_shift_correlations_match_direct_masked_pearson():
    rng=np.random.default_rng(18)
    x=rng.normal(size=(3,23));x[0,[1,6,11]]=np.nan;x[1,[0,4]]=np.nan
    pairs=np.array([[0,1],[1,2]])
    actual,_=shifted_pair_correlations(x,pairs,minimum_count=10)
    for i,(a,b) in enumerate(pairs):
        for lag in range(23):
            y=np.roll(x[b],lag);mask=np.isfinite(x[a])&np.isfinite(y)
            expected=np.corrcoef(x[a,mask],y[mask])[0,1]
            np.testing.assert_allclose(actual[i,lag],expected,atol=1e-12)


def test_convolution_conservatively_bounds_enumerated_null():
    arrays=[np.array([[.6123,-.1447,.2358],[.0123,-.1324,.2812]]),
            np.array([[.4321,-.2942],[np.nan,np.nan]]),
            np.array([[.1513,-.2641,.7188],[.6541,-.5321,.1163]])]
    observed=np.array([1.1234,.4213])
    p=combined_shift_tail(arrays,observed,step=.001)
    for row in range(2):
        values=[a[row] for a in arrays if np.isfinite(a[row]).all()]
        exact=np.array([sum(x) for x in itertools.product(*values)])
        truth=np.mean(abs(exact)>=abs(observed[row]))
        upper=np.mean(abs(exact)>=abs(observed[row])-len(values)*.001-1e-12)
        assert truth-1e-12<=p[row]<=upper+1e-12


if __name__=='__main__':
    test_shift_correlations_match_direct_masked_pearson()
    test_convolution_conservatively_bounds_enumerated_null()
    print('Pairwise correlation and null-tail tests passed.')
