import tempfile
from pathlib import Path
import shutil
import unittest

import pandas as pd

from section5_evaluation import ROOT
from section5_final_summary import audit_final


class FinalSummaryTests(unittest.TestCase):
    def test_published_holdout_reconciles_all_dimensions(self):
        metrics, groups, coverage = audit_final(ROOT / "section5_results/final_2024")
        self.assertEqual(len(metrics), 10)
        self.assertEqual(set(coverage.test_rows), {2165542})
        self.assertEqual(len(groups.loc[groups.dimension.eq("month")]), 120)

    def test_corrupted_group_score_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "source"
            shutil.copytree(ROOT / "section5_results/final_2024", folder)
            path = folder / "error_breakdowns_2024.csv"
            groups = pd.read_csv(path)
            groups.loc[0, "rmse"] += 10
            groups.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "reconciliation"):
                audit_final(folder)

    def test_missing_month_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "source"
            shutil.copytree(ROOT / "section5_results/final_2024", folder)
            path = folder / "error_breakdowns_2024.csv"
            groups = pd.read_csv(path)
            groups = groups.loc[~(groups.dimension.eq("month") & groups.group.eq("2024-01"))]
            groups.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                audit_final(folder)
