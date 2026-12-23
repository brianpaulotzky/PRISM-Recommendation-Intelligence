import json,unittest
from pathlib import Path
import numpy as np
from phase7 import estimates,support,crossfit,ab_result,required_n,power_curve

class TestCounterfactual(unittest.TestCase):
    def test_exact_logging(self):
        x=np.ones((8,2,1));a=np.array([0,1,1,0,0,1,1,0]);r=np.array([1.,0.,1.,0.,1.,1.,0.,0.])
        pi=np.full((8,2),.5)
        out,diag=estimates(x,a,r,pi,pi)
        for k in ("IPS","SNIPS"):self.assertAlmostEqual(out[k]["estimate"],r.mean())
        self.assertAlmostEqual(diag["ess"],8)
    def test_no_support(self):
        x=np.ones((4,2,1));pi=np.full((4,2),.5);mu=np.tile([1.,0.],(4,1))
        self.assertFalse(support(pi,mu))
        with self.assertRaises(ValueError):estimates(x,np.zeros(4,int),np.ones(4),pi,mu)
    def test_cross_fit(self):
        x=np.ones((8,2,1));a=np.array([0,0,1,1,0,0,1,1]);r=np.ones(8)
        q=crossfit(x,a,r);r[::2]=0
        np.testing.assert_allclose(crossfit(x,a,r)[::2],q[::2])
    def test_ab(self):
        result=ab_result(np.tile([1,0],100),np.ones(200))
        self.assertAlmostEqual(result["difference"],.5)
        self.assertLess(result["p_value"],.05)
        self.assertGreater(required_n(.3,.31),required_n(.3,.35))
        self.assertGreater(required_n(.3,.35,.9),required_n(.3,.35,.8))
    def test_artifact(self):
        d=json.loads(Path("docs/phase7.json").read_text())
        self.assertTrue(d["simulated"]);self.assertEqual(len(d["seeds"]),120)
        self.assertFalse(d["scenarios"]["No support"]["supported"])
        self.assertGreater(d["scenarios"]["Healthy overlap"]["mean_ess"],d["scenarios"]["Weak overlap"]["mean_ess"])
        self.assertEqual(len(d["monitoring"]),8)
        self.assertTrue(any("Low overlap ESS" in w["alerts"] for w in d["monitoring"]))
        for r in d["scenarios"].values():
            if r["supported"]:
                for v in r["estimators"].values():self.assertTrue(0<=v["coverage"]<=1)
