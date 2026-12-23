import json
from pathlib import Path
import unittest
import numpy as np
from phase2 import fold_als, svd_factors, list_quality, Models
from prism import EXPECTED_SHA256

class TestPhase2(unittest.TestCase):
    def test_fold_als_empty(self):
        y=np.array([[1.,0.],[0.,1.],[.3,.5]])
        self.assertTrue(np.allclose(fold_als(y,np.zeros(3)),0))
        self.assertGreater(fold_als(y,np.array([1,0,0]))[0],0)
    def test_svd_deterministic(self):
        p=np.random.default_rng(42).integers(0,2,(20,25)).astype(float)
        a=svd_factors(p,4);b=svd_factors(p,4)
        self.assertTrue(np.allclose(a@a.T,b@b.T))
        self.assertTrue(np.allclose(a.T@a,np.eye(4)))
    def test_diversity(self):
        genre=np.eye(3);pop=np.array([10.,3.,0.])
        self.assertAlmostEqual(list_quality(np.array([0,1]),genre,pop)["genre_diversity"],1.)
        self.assertGreater(list_quality(np.array([2]),genre,pop)["novelty_bits"],list_quality(np.array([0]),genre,pop)["novelty_bits"])
    def test_artifact(self):
        d=json.loads((Path(__file__).parents[1]/"docs/phase2.json").read_text())
        self.assertEqual(d["sha256"],EXPECTED_SHA256)
        self.assertLess(d["validation_cutoff"],d["test_cutoff"])
        self.assertEqual(d["fit_rows"]+d["validation_rows"],d["train_rows"])
        self.assertEqual(d["train_rows"]+d["test_rows"],100000)
        self.assertEqual(d["cohorts"]["warm"]["users"],95)
        self.assertEqual(d["cohorts"]["cold_onboard"]["users"],192)
        self.assertGreaterEqual(d["cohorts"]["cold_onboard"]["mean_onboarding_ratings"],5)
        for c in d["cohorts"].values():
            for m in c["models"].values():
                for k,v in m.items():
                    self.assertTrue(0<=v["ndcg"]<=1)
                    self.assertTrue(0<=v["genre_diversity"]<=1)
                    self.assertGreaterEqual(v["novelty_bits"],0)
