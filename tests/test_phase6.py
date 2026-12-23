import unittest
import numpy as np
import json
from pathlib import Path
from phase6 import ARMS,POLICIES,Learner,simulate,probabilities,historical_gate

class TestBandits(unittest.TestCase):
    def test_gate(self):
        v={a:{"ndcg":1.,"cold_recall":1.} for a in ARMS}
        v["Tail discovery"]["ndcg"]=.8
        v["Diverse"]["cold_recall"]=.5
        _,_,eligible=historical_gate([v,v])
        self.assertEqual(eligible,[0,1])
    def test_selected_feedback(self):
        x=np.ones((4,7))
        for name in POLICIES:
            l=Learner(name,[0,2],7,42)
            a=l.choose(x);self.assertIn(a,[0,2]);l.update(a,x[a],1)
            self.assertEqual(l.n.sum(),1);self.assertEqual(l.s.sum(),1)
    def test_linucb_inverse(self):
        l=Learner("LinUCB",[0,1],7,1);x=np.arange(7)/7;l.update(1,x,1)
        np.testing.assert_allclose(l.inv[1],np.linalg.inv(np.eye(7)+np.outer(x,x)),atol=1e-12)
        np.testing.assert_allclose(l.inv[0],np.eye(7))
    def test_simulation(self):
        x=np.ones((3,4,7))*.3;x[:,:,0]=1
        shares=np.tile([.2,.2,.5,.1],(3,4,1))
        self.assertTrue(np.all((probabilities(x)>0)&(probabilities(x)<1)))
        a=simulate(x,shares,[0,2],"Drift",12,50,10)
        self.assertEqual(a,simulate(x,shares,[0,2],"Drift",12,50,10))
        for v in a.values():
            self.assertGreaterEqual(v["regret"],0)
            self.assertEqual(v["arm_share"][1],0)
            self.assertAlmostEqual(sum(v["arm_share"]),1)
            self.assertAlmostEqual(v["exposure"][3],.1)
            self.assertEqual(len(v["curve_reward"]),5)
    def test_artifact(self):
        d=json.loads(Path("docs/phase6.json").read_text())
        self.assertTrue(d["simulated"]);self.assertEqual(len(d["seeds"]),20)
        for s in d["scenarios"].values():
            for regime,policies in s.items():
                self.assertEqual(set(policies),set(POLICIES))
                for a in policies.values():
                    self.assertGreaterEqual(a["regret"],0)
                    self.assertGreaterEqual(a["exposure"][3],.1-1e-9)
                    self.assertAlmostEqual(sum(a["arm_share"]),1)
                    if regime=="Validation gated":
                        for j,name in enumerate(d["arms"]):
                            if name not in d["validation"]["eligible"]:self.assertEqual(a["arm_share"][j],0)
