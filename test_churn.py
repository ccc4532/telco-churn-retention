import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn import evaluate_targeting, rank_customers, submission, tree_features


class ChurnTest(unittest.TestCase):
    def test_budget_uses_stable_ranking_and_same_size_random_comparison(self):
        ids = pd.Series(["02", "01", "03", "04", "05", "06", "07", "08", "09", "10"])
        labels = pd.Series([1, 1, 0, 0, 0, 0, 1, 0, 0, 0])
        ranked = rank_customers(ids, [.9, .9, .8, .7, .6, .5, .4, .3, .2, .1], labels)
        self.assertEqual(ranked["customer_id"].head(2).tolist(), ["01", "02"])
        top, profit = evaluate_targeting(ranked, cost=10, value=200, success_rates=[0.2])
        result = top.loc[top["budget"].eq(.2)].iloc[0]
        self.assertEqual((result["contacts"], result["captured"]), (2, 2))
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["lift"], 1 / .3)
        self.assertAlmostEqual(result["break_even"], .05)
        scenario = profit.loc[profit["budget"].eq(.2)].iloc[0]
        self.assertAlmostEqual(scenario["ranked_net"], 60)
        self.assertAlmostEqual(scenario["random_net"], 4)

    def test_lightgbm_categories_are_learned_from_training_only(self):
        from churn import CATEGORICAL

        train = pd.DataFrame({column: ["known"] for column in CATEGORICAL})
        validation = pd.DataFrame({column: ["unseen"] for column in CATEGORICAL})
        train, validation = tree_features(train, validation)
        self.assertTrue(validation.isna().all().all())
        self.assertEqual(train["Contract"].cat.categories.tolist(), ["known"])

    def test_submission_respects_sample_order_and_keeps_leading_zeroes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sample = folder / "sample.csv"
            sample.write_text("id,Churn\n001,0\n002,0\n", encoding="utf-8")
            result = folder / "output.csv"
            submission(result, ("id", pd.Series(["002", "001"])), [.6, .4], sample)
            self.assertEqual(result.read_text(encoding="utf-8"), "id,Churn\n001,0.4\n002,0.6\n")


if __name__ == "__main__":
    unittest.main()
