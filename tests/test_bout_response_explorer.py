"""Check cosine response changes and alignment after drift filtering and sorting."""
import base64
import gzip
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from src.experiments.tuning import bout_response_explorer as explorer


class CosineResponseChangeTest(unittest.TestCase):
    def test_shape_scale_sign_and_full_window_support(self):
        responses = np.zeros((30,4,2))
        responses[:20] = [1,-1]
        responses[20:] = [[7,-7],[-1,1],[1,1],[0,0]]
        distances = explorer.cosine_response_change(responses,5,20)
        self.assertEqual(distances.shape,(26,4))
        np.testing.assert_allclose(distances[:16],0,atol=1e-14)
        np.testing.assert_allclose(distances[-1,:3],[0,2,1],atol=1e-14)
        self.assertTrue(np.isnan(distances[-1,3]))
        np.testing.assert_allclose(
            explorer.cosine_response_change(responses*13,5,20),distances,atol=1e-14)

    def test_average_vectors_before_normalizing(self):
        responses = np.zeros((25,1,2))
        responses[:20,0] = [1,0]
        responses[20:24,0] = [1,1]
        responses[24,0] = [9,-1]
        distances = explorer.cosine_response_change(responses,5,20)
        self.assertAlmostEqual(distances[-1,0],1-13/np.sqrt(178))
        # The first mixed window contains three reference and two new trials.
        self.assertAlmostEqual(distances[17,0],1-5/np.sqrt(29))

    def test_zero_reference_and_invalid_inputs(self):
        responses = np.zeros((25,1,2))
        responses[20:] = 1
        self.assertTrue(np.isnan(explorer.cosine_response_change(responses,5,20)).all())
        with self.assertRaisesRegex(ValueError,'Insufficient trials'):
            explorer.cosine_response_change(responses[:19],5,20)
        with self.assertRaisesRegex(ValueError,'odd positive'):
            explorer.cosine_response_change(responses,4,20)


class ExplorerDriftFilterTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name)
        (self.source/'cache').mkdir()
        self.cfg = OmegaConf.create({'source':str(self.source),
                                     'output':str(self.source/'explorer.html')})
        OmegaConf.save(OmegaConf.create({
            'recording':'test', 'bin_size_s':.1, 'response_start_s':-.5,
            'baseline_start_s':-2., 'baseline_stop_s':-.5,
            'response_stop_s':3., 'rolling_trials':5, 'reference_trials':20}),
            self.source/'config.yaml')
        ids = [10,20,30,40]
        pd.DataFrame({'id':ids,'label':['D1']*4,'ccf_acronym':['CP']*4}).to_csv(
            self.source/'neuron_scales.csv',index=False)
        pd.DataFrame({'condition':np.repeat(explorer.CONDITIONS,25)}).to_csv(
            self.source/'trials.csv',index=False)
        counts = np.broadcast_to(np.array(ids)[None,:,None],(100,4,35))
        responses = counts*10
        responses[:,0,1::2] = -150
        responses[:,2] = 0
        baseline = np.zeros((100,4))
        baseline[:,2] = 300
        np.savez(self.source/'cache/response_change.npz',unit_ids=ids,
                 baseline_relative_response_hz=responses,baseline_hz=baseline)
        # Metadata order deliberately differs from the cached response order.
        self.metadata = pd.DataFrame({'id':[40,10,30,20],
                                      'drift_ptp':[np.inf,0.,2.,np.nan]})
        recording = patch.object(explorer,'Recording').start()
        self.addCleanup(patch.stopall)
        recording.return_value.__enter__.return_value.units = self.metadata
        ends = pd.DataFrame({'condition':np.repeat(explorer.CONDITIONS,25),
                             'condition_trial':np.tile(np.arange(1,26),4),
                             'trial_duration_s':1.,
                             'mean_duration_s':1+np.arange(100)/100})
        patch.object(explorer,'bout_end_summary',return_value=(None,ends)).start()

    def test_filter_keeps_panels_and_signed_responses_aligned(self):
        output = explorer.build(self.cfg).read_text()
        data = json.loads(output.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual([unit['id'] for unit in data['neurons']],[10,30])
        self.assertEqual(data['offsetRollingTrials'],20)
        for condition,panel in enumerate(data['panels']):
            self.assertEqual(panel['ids'],[30,10])
            self.assertEqual(panel['meanOffset'],1.)
            np.testing.assert_array_equal(panel['rollingOffsets'],
                                          1+np.arange(condition*25,(condition+1)*25)/100)
            image = plt.imread(BytesIO(base64.b64decode(panel['image'])))
            expected = BytesIO()
            cmap = plt.get_cmap('viridis').with_extremes(bad='#d9d9d9')
            plt.imsave(expected,np.array([[np.nan]*21,[0]*21]),format='png',
                       cmap=cmap,vmin=0,vmax=2)
            expected.seek(0)
            np.testing.assert_array_equal(image,plt.imread(expected))
        for unit in data['neurons']:
            values = np.frombuffer(gzip.decompress(base64.b64decode(unit['responses'])),dtype='<f4')
            self.assertEqual(len(values),100*35)
            expected = np.zeros((100,35))
            if unit['id']==10:
                expected[:,::2] = 100
                expected[:,1::2] = -150
            np.testing.assert_array_equal(values,expected.ravel())
            self.assertEqual(unit['colorLimitHz'],150 if unit['id']==10 else 1)

    def test_baseline_relative_averaging_stays_within_conditions(self):
        path = self.source/'cache/response_change.npz'
        with np.load(path) as cache:
            arrays = dict(cache)
        for condition in range(4):
            amplitudes = np.arange(25)+1+condition*100
            arrays['baseline_relative_response_hz'][condition*25:(condition+1)*25,0] = amplitudes[:,None]
            arrays['baseline_relative_response_hz'][condition*25:(condition+1)*25,0,0] *= -2
        np.savez(path,**arrays)
        output = explorer.build(self.cfg).read_text()
        data = json.loads(output.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        neuron = next(unit for unit in data['neurons'] if unit['id']==10)
        values = np.frombuffer(gzip.decompress(base64.b64decode(neuron['responses'])),dtype='<f4').reshape(4,25,35)
        for condition in range(4):
            for trial in [0,1,2,12,23,24]:
                first,last = max(0,trial-2),min(24,trial+2)
                mean = (first+last)/2+1+condition*100
                np.testing.assert_array_equal(values[condition,trial],[-2*mean]+[mean]*34)

    def test_empty_population_fails_before_writing(self):
        self.metadata['drift_ptp'] = np.nan
        with self.assertRaisesRegex(ValueError,'No neurons with finite drift_ptp'):
            explorer.build(self.cfg)
        self.assertFalse(Path(self.cfg.output).exists())


if __name__ == '__main__':
    unittest.main()
