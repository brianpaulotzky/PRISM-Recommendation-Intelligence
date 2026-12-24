import json
import tempfile
import unittest
from pathlib import Path
from phase10 import build

class TestRelease(unittest.TestCase):
    def test_release_reproduces(self):
        d=build("docs")
        self.assertEqual(d,json.loads(Path("docs/phase10.json").read_text()))
        self.assertEqual(len(d["source_sha256"]),9)
        self.assertEqual(d["cohorts"]["warm"]["users"],95)
        self.assertEqual(d["cohorts"]["full"]["users"],98)
        self.assertFalse(d["evidence"]["production_deployed"])

    def test_cohort_leaders_and_reference(self):
        d=build("docs")
        self.assertEqual(d["cohorts"]["warm"]["models"][0]["model"],"SVD-16")
        full=d["cohorts"]["full"]["models"]
        self.assertEqual(full[0]["model"],"Quota 0% / MMR 0.15")
        self.assertEqual([x["model"] for x in full if x["role"]=="Phase 8 reference"],["Quota 10% / MMR 0"])
        self.assertEqual(len({x["model"] for x in full}),len(full))
        self.assertEqual(len({x["model"] for x in d["cohorts"]["warm"]["models"]}),len(d["cohorts"]["warm"]["models"]))
