import unittest
import json
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from watchlist import COUNTS, FEATURES, make_month, mid, rank, evidence
from review import verify, local_model
from unittest.mock import patch
from urllib.error import URLError


def synthetic():
    a = mid(pd.Period("2022-12"))
    return pd.DataFrame([
        ["prior", a, 5, 2, 4, 0, 0, 0, 0, 0],
        ["prior", a + 1, 9, 7, 9, 0, 0, 0, 0, 0],
        ["future", a + 1, 30, 30, 30, 0, 0, 0, 0, 0],
        ["tiny", a, 1, 0, 1, 0, 0, 0, 0, 0],
    ], columns=["product", "month_id", *COUNTS])


class Tests(unittest.TestCase):
    def test_future_mutations_cannot_change_eligibility_or_features(self):
        month = pd.Period("2023-01")
        x = synthetic()
        changed = x.copy()
        changed.loc[changed.month_id >= mid(month), COUNTS] = 999
        a, c = make_month(x, month)
        b, _ = make_month(changed, month)
        self.assertEqual(a["product"].tolist(), ["prior"])
        self.assertEqual(a.y.tolist(), [7])
        self.assertEqual(c["first_seen_negative"], 30)
        assert_frame_equal(a[FEATURES], b[FEATURES])

    def test_queue_no_labels(self):
        d = make_month(synthetic(), pd.Period("2023-01"), labels=False)
        self.assertNotIn("y", d.columns)

    def test_budget_and_ties(self):
        f = pd.DataFrame({"product": list(reversed(list("abcdefghijkl"))), "recent_negative": [1]*12})
        self.assertEqual(rank(f, "recent_negative")["product"].tolist(), list("abcdefghij"))

    def test_saved_results_slots_privacy_and_failed_gate(self):
        result = json.loads(Path("results/metrics.json").read_text())["holdout"]
        self.assertEqual(result["slots"], 80)
        self.assertEqual(result["baseline_negatives"], sum(r[result["selected_baseline"]] for r in result["monthly"]))
        self.assertFalse(result["meets_target"])
        cases = json.loads(Path("results/review_cases.json").read_text())
        self.assertEqual(len(cases), 10)
        for c in cases:
            self.assertEqual(set(c), {"case_id", "period", "facts"})

    def test_aggregate_evidence_and_agent_guard(self):
        d = make_month(synthetic(), pd.Period("2023-01"), labels=False)
        d["model"] = 2.
        c = evidence(d.iloc[0], "CASE-01")
        self.assertNotIn("product", c)
        self.assertNotIn("theme_packaging", c["facts"])
        valid = {"action":"monitor","citations":["reviews_last_3_months","negative_last_3_months"]}
        self.assertEqual(verify(c, valid)["status"], "needs_human_review")
        with self.assertRaises(ValueError):
            verify(c, {**valid, "citations":valid["citations"]+["invented"]})
        with patch("review.open_local_json", side_effect=URLError("offline")):
            self.assertEqual(local_model("unavailable", c)["status"], "agent_unavailable_or_unverified")


if __name__ == "__main__":
    unittest.main()
