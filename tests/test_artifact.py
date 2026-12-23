import json
import unittest
from pathlib import Path
from prism import EXPECTED_SHA256

class TestArtifact(unittest.TestCase):
    def test_measured_artifact_schema(self):
        d=json.loads((Path(__file__).resolve().parents[1]/"docs/results.json").read_text())
        self.assertEqual(d["sha256"],EXPECTED_SHA256)
        self.assertEqual(d["train_rows"]+d["test_rows"],d["rows"])
        self.assertEqual(d["eligible_positives"]+d["excluded_cold_user_positives"]+d["excluded_cold_item_positives"],d["test_positives"])
        self.assertGreater(d["evaluated_users"],0)
        self.assertEqual(len(d["sample"]),350)
        for point in d["sample"]:
            self.assertEqual(set(point),{"user_history","item_popularity"})
            self.assertGreater(point["user_history"],0)
            self.assertGreater(point["item_popularity"],0)
        self.assertEqual(set(d["models"]),{"Popularity","Item cosine CF"})
        for model in d["models"].values():
            self.assertEqual(set(model),{"5","10","20"})
            for row in model.values():
                self.assertEqual(set(row),{"precision","recall","ndcg","mrr","map","hit_rate","coverage"})
                for value in row.values(): self.assertTrue(0<=value<=1)
