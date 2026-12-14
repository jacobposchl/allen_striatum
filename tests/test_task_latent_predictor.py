"""The partially pooled regression must solve the stated ridge objective."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.experiments.reconstruction.task_latent_predictor import sufficient_statistics,fit_model,predict


def test_partial_pooling_matches_dense_ridge():
    rng=np.random.default_rng(9)
    neuron=np.repeat(np.arange(3),[15,21,18])
    x=rng.normal(size=(len(neuron),4));y=rng.normal(size=(len(neuron),7))
    stats=sufficient_statistics(x,y,neuron,np.arange(len(neuron)))
    xc=x-stats['xmean'][neuron];yc=y-stats['ymean'][neuron]
    design=np.concatenate([xc,*[xc*(neuron==i)[:,None] for i in range(3)]],axis=1)
    penalty=np.diag(np.r_[np.full(4,2.),np.full(12,7.)])
    solution=np.linalg.solve(design.T @ design+penalty,design.T @ yc)
    model=fit_model(stats,2.,7.)
    np.testing.assert_allclose(model['shared'],solution[:4],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(model['slopes']-model['shared'],solution[4:].reshape(3,4,7),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(predict(model,x,neuron),stats['ymean'][neuron]+design @ solution,atol=1e-6)
    shared=fit_model(stats,2.)
    direct=np.linalg.solve(xc.T @ xc+2*np.eye(4),xc.T @ yc)
    np.testing.assert_allclose(shared['shared'],direct,rtol=1e-10,atol=1e-10)

if __name__=='__main__':
    test_partial_pooling_matches_dense_ridge()
    print('Passed: shared and neuron-specific solution equals independent dense ridge fit.')
