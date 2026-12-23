import json
from pathlib import Path
import unittest
import numpy as np
from phase5 import tiers,gini,interval,partition,paired
from prism import EXPECTED_SHA256

class TestPhase5(unittest.TestCase):
    def test_tiers(self):
        known=np.array([True]*10+[False]*2)
        t=tiers(known,np.arange(12))
        self.assertEqual(np.bincount(t).tolist(),[5,3,2,2])
    def test_constant_bootstrap(self):
        r=interval(np.ones(7))
        self.assertEqual(r,{"mean":1.,"low":1.,"high":1.,"n":7})
    def test_gini(self):
        self.assertAlmostEqual(gini([2,2,2]),0)
        self.assertAlmostEqual(gini([0,0,3]),2/3)
    def test_partition(self):
        g,q=partition(np.arange(12))
        self.assertEqual(np.bincount(g).tolist(),[4,4,4])
    def test_artifacts(self):
        root=Path(__file__).parents[1]/'docs'
        d=json.loads((root/'phase5.json').read_text());p4=json.loads((root/'phase4.json').read_text())
        self.assertEqual(d['sha256'],EXPECTED_SHA256)
        self.assertEqual(d['test']['users'],98)
        choice=d['selection']['policy']
        s=d['selection']['statistics'][choice]
        self.assertGreaterEqual(s['ndcg'],d['selection']['ndcg_floor'])
        self.assertGreaterEqual(s['cold_recall'],d['selection']['cold_recall_floor'])
        base=d['test']['models']['Tail boost 0']
        self.assertAlmostEqual(base['overall']['ndcg']['mean'],p4['test']['models'][p4['selection']['policy']]['10']['all']['ndcg'])
        for m in d['test']['models'].values():
            for k in ('catalog_share','slot_share','discounted_share','target_share'):
                self.assertAlmostEqual(sum(x[k] for x in m['exposure'].values()),1)
            for g in m['groups'].values(): self.assertEqual(sum(v['users'] for v in g.values()),98)
        self.assertGreater(d['paired_vs_phase4']['tail_share']['low'],0)
        self.assertLess(d['paired_vs_phase4']['ndcg']['high'],0)
