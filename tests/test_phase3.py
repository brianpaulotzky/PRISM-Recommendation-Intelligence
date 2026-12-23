import json
from pathlib import Path
import unittest
import numpy as np
from phase3 import Catalog, Neural
from prism import EXPECTED_SHA256

class TestNeural(unittest.TestCase):
    def fixture(self):
        rows=np.array([[1,1,5,1],[1,2,4,2],[2,2,5,1],[2,3,4,3]])
        metadata={i:np.eye(19)[i] for i in range(1,5)}
        c=Catalog(rows,metadata)
        return c
    def test_no_cold_interactions(self):
        c=self.fixture()
        self.assertFalse(c.known[3])
        self.assertEqual(c.pop[3],0)
        self.assertTrue(all(3 not in x for x in c.neg))
    def test_two_architectures(self):
        for kind in ("Two-tower","NCF"):
            c=self.fixture();a=Neural(c,kind);b=Neural(c,kind)
            self.assertTrue(np.isfinite(a.epoch()))
            b.epoch()
            self.assertTrue(np.allclose(a.item_vectors(),b.item_vectors()))
            self.assertTrue(np.all(a.w["ie"][-1]==0))
            self.assertTrue(np.all(a.w["ue"][-1]==0))
            self.assertEqual(a.scores(0,a.item_vectors()).shape,(4,))
    def test_artifact(self):
        d=json.loads((Path(__file__).parents[1]/"docs/phase3.json").read_text())
        self.assertEqual(d["sha256"],EXPECTED_SHA256)
        self.assertLess(d["validation_cutoff"],d["test_cutoff"])
        self.assertEqual(d["cohorts"]["warm"]["users"],95)
        self.assertEqual(d["cohorts"]["cold_only"]["positives"],41)
        self.assertEqual(d["cohorts"]["cold_full"]["users"],d["cohorts"]["cold_only"]["users"])
        self.assertEqual(len(d["embedding_sample"]),350)
        for c in d["cohorts"].values():
            for model in c["models"].values():
                for v in model.values():
                    self.assertTrue(0<=v["ndcg"]<=1)
                    self.assertTrue(0<=v["recall"]<=1)
        for val in d["cohorts"]["warm"]["latency"].values():
            self.assertGreaterEqual(val["p95_ms"],val["p50_ms"])
