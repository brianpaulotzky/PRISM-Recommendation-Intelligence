import json
from pathlib import Path
import unittest
import numpy as np
from phase4 import rerank,fit_pairwise,scale,choose
from prism import EXPECTED_SHA256

class TestPhase4(unittest.TestCase):
    def test_pairwise_learning(self):
        w=fit_pairwise(np.array([[1.,-1.],[2.,-1.],[1.,-2.]]),steps=80)
        self.assertGreater(w[0],0)
        self.assertLess(w[1],0)
    def test_quota_and_mask(self):
        score=np.arange(10.,0,-1);seen=np.array([True]+[False]*9)
        known=np.array([True]*7+[False]*3);genre=np.eye(10)
        rec=rerank(score,seen,known,genre,5,.4,0)
        self.assertNotIn(0,rec)
        self.assertEqual(len(set(rec)),5)
        self.assertGreaterEqual((~known[rec]).sum(),2)
    def test_diversity_penalty(self):
        scores=np.array([1.,.95,.9]);g=np.array([[1.,0.],[1.,0.],[0.,1.]])
        base=rerank(scores,np.zeros(3,bool),np.ones(3,bool),g,2,0,0)
        diverse=rerank(scores,np.zeros(3,bool),np.ones(3,bool),g,2,0,.6)
        self.assertEqual(base.tolist(),[0,1]);self.assertEqual(diverse.tolist(),[0,2])
    def test_artifact(self):
        d=json.loads((Path(__file__).parents[1]/"docs/phase4.json").read_text())
        self.assertEqual(d['sha256'],EXPECTED_SHA256)
        self.assertEqual(d['test']['users']['all'],98)
        self.assertEqual(d['test']['positives']['cold'],41)
        self.assertEqual(len(d['validation_windows']),2)
        self.assertEqual(len(d['features']),len(d['weights']))
        choice=d['selection']['policy']
        self.assertGreaterEqual(d['selection']['validation'][choice]['mean_all_ndcg'],d['selection']['ndcg_floor'])
        self.assertGreater(d['test']['models'][choice]['10']['cold_exposure'],0)
        self.assertEqual(d['test']['models']['Pairwise ranker']['10']['cold_exposure'],0)
        self.assertLess(d['validation_windows'][0]['end'],d['validation_windows'][1]['end'])
