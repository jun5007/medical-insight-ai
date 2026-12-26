from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import pandas as pd

from medical_insight_service import anomaly_lookup, compare_regions, prediction_error, query_metric, trend_analysis
from medical_insight_service.tools import PANEL_PATH, PREDICTIONS_PATH, SAMPLE_WARNING

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_sample_data import render


class AnalysisToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = pd.read_csv(PANEL_PATH, encoding="utf-8-sig", dtype={"region_id": str})
        cls.predictions = pd.read_csv(PREDICTIONS_PATH, encoding="utf-8-sig", dtype={"region_id": str})
        cls.anomalies = cls.predictions[cls.predictions["anomaly_level"].gt(0)]

    def test_01_region_period_query_matches_pandas(self):
        result = query_metric("서울", 2024, 1, "R03AK_usage_per_1000")
        expected = self.panel.query("region == '서울특별시' and year == 2024 and month == 1")["R03AK_usage_per_1000"].iloc[0]
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["data"]["value"], expected)
        self.assertTrue(result["data"]["is_observed"])

    def test_02_unknown_region_is_explicit_error(self):
        result = query_metric("없는지역", 2024, 1, "patient_count")
        self.assertEqual(result["error"]["code"], "INVALID_REGION")

    def test_03_out_of_range_year_is_error(self):
        result = query_metric("서울", 2026, 1, "patient_count")
        self.assertEqual(result["error"]["code"], "INVALID_PERIOD")

    def test_04_period_filter_has_exact_rows(self):
        result = compare_regions(["서울", "충남"], 2024, 2024, "R03AK_usage_per_1000")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["row_count"], 24)
        self.assertEqual(len(result["data"]["monthly"]), 24)

    def test_05_region_comparison_mean_matches_pandas(self):
        result = compare_regions(["서울", "충남"], 2024, 2024, "R03AK_usage_per_1000", "mean")
        observed = {row["region"]: row["value"] for row in result["data"]["summary"]}
        expected = self.panel.query("year == 2024 and region in ['서울특별시', '충청남도']").groupby("region")["R03AK_usage_per_1000"].mean()
        for region, value in expected.items():
            self.assertAlmostEqual(observed[region], value)

    def test_06_monthly_trend_change_and_rate_match_pandas(self):
        result = trend_analysis("대전", "R03AK_usage_per_1000", 2024, 2024)
        source = self.panel.query("region == '대전광역시' and year == 2024").sort_values("year_month")
        first, second = source["R03AK_usage_per_1000"].iloc[:2]
        point = result["data"]["points"][1]
        self.assertAlmostEqual(point["change_from_previous"], second - first)
        self.assertAlmostEqual(point["change_rate_pct"], (second - first) / first * 100)

    def test_07_prediction_result_matches_stored_csv(self):
        row = self.predictions.iloc[0]
        result = prediction_error(row["region"], 2025, int(row["target_month"][5:7]))
        self.assertAlmostEqual(result["data"]["actual"], row["actual"])
        self.assertAlmostEqual(result["data"]["prediction"], row["prediction"])
        self.assertAlmostEqual(result["data"]["residual"], row["actual"] - row["prediction"])
        self.assertFalse(result["data"]["is_new_prediction"])

    def test_08_anomaly_candidate_matches_saved_artifacts(self):
        row = self.anomalies.sort_values("anomaly_level", ascending=False).iloc[0]
        result = anomaly_lookup(row["region"], 2025, int(row["target_month"][5:7]))
        self.assertEqual(result["data"]["anomaly_level"], int(row["anomaly_level"]))
        self.assertTrue(result["data"]["is_anomaly_candidate"])

    def test_09_missing_and_zero_remain_distinct(self):
        missing = query_metric("세종", 2018, 1, "avg_temp")
        zero_row = self.panel[self.panel["tertiary_hospital_count"].eq(0)].iloc[0]
        zero = query_metric(zero_row["region"], int(zero_row["year"]), int(zero_row["month"]), "tertiary_hospital_count")
        self.assertIsNone(missing["data"]["value"])
        self.assertTrue(missing["data"]["is_missing"])
        self.assertEqual(zero["data"]["value"], 0)
        self.assertFalse(zero["data"]["is_missing"])

    def test_10_suppressed_detail_cells_are_not_zero_filled(self):
        row = self.panel[~self.panel["R03AK_detail_complete"]].iloc[0]
        result = query_metric(row["region"], int(row["year"]), int(row["month"]), "R03AK_usage")
        quality = result["data"]["data_quality"]
        self.assertFalse(quality["detail_complete"])
        self.assertGreater(quality["suppressed_cells"], 0)
        self.assertFalse(quality["suppressed_cells_replaced_with_zero"])
        self.assertGreater(result["data"]["value"], 0)

    def test_11_ratio_sum_is_rejected(self):
        result = compare_regions(["서울", "충남"], 2024, 2024, "R03AK_usage_per_1000", "sum")
        self.assertEqual(result["error"]["code"], "AGGREGATION_NOT_ALLOWED")

    def test_12_raw_r03ak_r03dc_direct_comparison_is_rejected(self):
        result = compare_regions(["서울", "충남"], 2024, 2024, ["R03AK_usage", "R03DC_usage"], "mean")
        self.assertEqual(result["error"]["code"], "INVALID_METRIC")
        self.assertIn("직접 비교", result["error"]["message"])

    def test_13_all_tool_results_are_json_serializable(self):
        results = [query_metric("서울", 2024, 1, "patient_count"),
                   compare_regions(["서울", "충남"], 2024, 2024, "patient_count"),
                   trend_analysis("서울", "pm10", 2024, 2024), prediction_error("서울", 2025, 1),
                   anomaly_lookup("서울", 2025, 1)]
        for result in results:
            json.dumps(result, ensure_ascii=False, allow_nan=False)
            self.assertIn(SAMPLE_WARNING, result["warnings"])

    def test_14_row_count_and_level_zero_consistency(self):
        self.assertEqual(len(self.predictions), 204)
        self.assertEqual(set(self.predictions["anomaly_level"]), {0, 1, 2, 3})
        normal = self.predictions[self.predictions["anomaly_level"].eq(0)].iloc[0]
        result = anomaly_lookup(normal["region"], 2025, int(normal["target_month"][5:7]))
        self.assertEqual(result["data"]["anomaly_level"], 0)
        self.assertFalse(result["data"]["is_anomaly_candidate"])
        self.assertIsNone(result["data"]["direction_90"])

    def test_15_committed_sample_files_match_generator(self):
        for path, text in render().items():
            with self.subTest(file=path.name):
                self.assertEqual(path.read_text(encoding="utf-8"), text)


if __name__ == "__main__":
    unittest.main()
