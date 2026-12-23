import json,tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from serving.api import create_app
from serving.fixture import fixture
from serving.registry import Registry,REFERENCE,FALLBACK

class TestServing(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name);fixture(self.path)
    def tearDown(self):self.tmp.cleanup()
    def test_reference_and_fallback(self):
        with TestClient(create_app(self.path)) as c:
            self.assertEqual(c.get("/health").json()["status"],"ready")
            for k in (5,10,20):
                r=c.get("/v1/recommend/1",params={"k":k}).json()
                self.assertEqual(r["model_version"],REFERENCE)
                self.assertEqual(len({i["item_id"] for i in r["recommendations"]}),k)
                self.assertGreaterEqual(sum(i["new_item"] for i in r["recommendations"]),round(k*.1))
            r=c.get("/v1/recommend/999").json()
            self.assertFalse(r["known_user"]);self.assertEqual(r["model_version"],FALLBACK)
            self.assertFalse(any(i["new_item"] for i in r["recommendations"]))
            self.assertIn(REFERENCE,c.get("/v1/models").json()["versions"])
    def test_validation_and_monitor(self):
        with TestClient(create_app(self.path)) as c:
            for u,k in [(1,10),(999,10),(998,10),(1,7),(-1,10)]:
                c.get(f"/v1/recommend/{u}",params={"k":k})
            m=c.get("/v1/metrics").json()
            self.assertEqual(m["total_recommendation_requests"],5)
            self.assertEqual(m["total_errors"],2)
            self.assertEqual(m["reference_quota_violations"],0)
            self.assertIn("Error rate above 1%",m["alerts"])
            self.assertIn("Cold-user mix above 20%",m["alerts"])
    def test_rollback(self):
        with TestClient(create_app(self.path,FALLBACK)) as c:
            self.assertEqual(c.get("/v1/recommend/1").json()["model_version"],FALLBACK)
    def test_checksum_and_version(self):
        with self.assertRaises(ValueError):Registry(self.path,"unknown")
        with (self.path/"snapshot.npz").open("ab") as f:f.write(b"tampering")
        with self.assertRaises(ValueError):Registry(self.path)
    def test_artifact(self):
        d=json.loads(Path("docs/phase8.json").read_text());self.assertTrue(d["synthetic_workload"])
        self.assertEqual([r["concurrency"] for r in d["results"]],[1,4,16])
        self.assertTrue(all(r["p99_ms"]>=r["p95_ms"]>=r["p50_ms"]>=0 and r["errors"]==0 for r in d["results"]))
        self.assertEqual(d["stress_monitor"]["total_errors"],5)
        self.assertEqual(d["artifact"]["training_users"],751)
