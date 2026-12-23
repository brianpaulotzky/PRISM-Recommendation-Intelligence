import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from phase9 import psi,gate,healthy,write_pointer,active_path
from serving.fixture import fixture
from serving.registry import Registry
from prism import EXPECTED_SHA256

class TestMLOps(unittest.TestCase):
    def test_drift(self):
        bins=[0,1,2,3]
        self.assertEqual(psi([0,1,2],[0,1,2],bins),0)
        self.assertGreater(psi([0]*100,[2]*100,bins),.2)
        with self.assertRaises(ValueError):psi([], [2],bins)

    def test_quality_gate(self):
        base={"users":76,"ndcg":.12,"recall":.10,"cold_share":.10}
        self.assertTrue(all(gate(base,base).values()))
        for key,bad in [("ndcg",.10),("recall",.08),("cold_share",0),("users",10)]:
            self.assertFalse(all(gate(base,{**base,key:bad}).values()))

    def test_health(self):
        self.assertTrue(healthy(.01,50))
        for a,b in [(.05,20),(0,80),(float("nan"),20),(-1,20)]:
            self.assertFalse(healthy(a,b))

    def test_pointer_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ("champion","challenger"):fixture(root/name)
            write_pointer(root,"champion")
            original=Registry(active_path(root)).recommend(1,10)
            write_pointer(root,"challenger")
            self.assertEqual(active_path(root).name,"challenger")
            write_pointer(root,"champion")
            self.assertEqual(Registry(active_path(root)).recommend(1,10),original)
            with self.assertRaises(ValueError):write_pointer(root,"../bad")
            (root/"challenger"/"snapshot.npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):write_pointer(root,"challenger")
            self.assertEqual(active_path(root).name,"champion")
            (root/"champion"/"registry.json").write_text("{}")
            with self.assertRaises(ValueError):active_path(root)

    def test_archive(self):
        d=json.loads(Path("docs/phase9.json").read_text())
        self.assertEqual(d["sha256"],EXPECTED_SHA256)
        self.assertGreater(d["training_pairs"]["challenger"],d["training_pairs"]["champion"])
        self.assertEqual(d["gate"],gate(**d["validation"]))
        self.assertEqual(d["decision"],"challenger" if all(d["gate"].values()) else "champion")
        self.assertEqual(d["active_release"],d["decision"])
        self.assertTrue(d["rollback"]["restored"])
        self.assertTrue(d["rollback"]["api_responses_identical"])
        self.assertGreater(d["synthetic_rating_shift_psi"],d["thresholds"]["psi"])
        self.assertEqual(d["drift_alerts"],[k for k,v in d["drift"].items() if v>=d["thresholds"]["psi"]])
