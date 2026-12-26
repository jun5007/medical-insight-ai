"""Regression tests for the pure web view models and Streamlit entry."""

from __future__ import annotations

import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from medical_insight_service.tools import SAMPLE_WARNING, anomaly_lookup, compare_regions, prediction_error, query_metric, trend_analysis
from medical_insight_service.web_helpers import (
    anomaly_plot_frame,
    comparison_frames,
    llm_ui_status,
    prediction_frame,
    public_source,
    trend_frame,
)


ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppTest(unittest.TestCase):
    def test_01_streamlit_module_import_has_no_api_call(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected API call")):
            module = importlib.import_module("medical_insight_service.streamlit_app")
        self.assertTrue(callable(module.main))

    def test_02_actual_lookup_changes_by_region(self):
        seoul = query_metric("서울", 2024, 1, "R03AK_usage_per_1000")
        chungnam = query_metric("충남", 2024, 1, "R03AK_usage_per_1000")
        self.assertEqual(seoul["status"], "ok")
        self.assertNotEqual(seoul["data"]["value"], chungnam["data"]["value"])

    def test_03_actual_lookup_changes_by_period(self):
        january = query_metric("서울", 2024, 1, "R03AK_usage_per_1000")
        february = query_metric("서울", 2024, 2, "R03AK_usage_per_1000")
        self.assertNotEqual(january["data"]["value"], february["data"]["value"])

    def test_04_trend_chart_data_is_exact_tool_output(self):
        result = trend_analysis("서울", "R03AK_usage_per_1000", 2024, 2024)
        frame = trend_frame(result)
        self.assertEqual(len(frame), 12)
        self.assertEqual(frame.iloc[0]["value"], result["data"]["points"][0]["value"])
        self.assertEqual(frame.iloc[-1]["value"], result["data"]["points"][-1]["value"])

    def test_05_comparison_chart_data_is_exact_tool_output(self):
        result = compare_regions(["서울", "충남"], 2024, 2024, "R03AK_usage_per_1000", "mean")
        summary, monthly = comparison_frames(result)
        self.assertEqual(len(summary), 2)
        self.assertEqual(len(monthly), 24)
        self.assertAlmostEqual(summary.iloc[0]["value"], result["data"]["summary"][0]["value"])

    def test_06_prediction_values_and_residual_are_preserved(self):
        result = prediction_error("대전", 2025, 2)
        frame = prediction_frame(result)
        self.assertEqual(frame["value"].tolist(), [result["data"]["actual"], result["data"]["prediction"]])
        self.assertAlmostEqual(result["data"]["residual"], result["data"]["actual"] - result["data"]["prediction"])

    def test_07_anomaly_level_and_intervals_are_preserved(self):
        result = anomaly_lookup("대전", 2025, 2)
        frame = anomaly_plot_frame(result)
        self.assertEqual(result["data"]["anomaly_level"], 3)
        self.assertEqual(frame.loc[frame["series"] == "실제값", "value"].iloc[0], result["data"]["actual"])

    def test_08_missing_or_invalid_result_gives_empty_chart_data(self):
        bad = trend_analysis("없는지역", "R03AK_usage_per_1000", 2024, 2024)
        self.assertTrue(trend_frame(bad).empty)
        self.assertEqual(bad["error"]["code"], "INVALID_REGION")

    def test_09_unconfigured_llm_status_is_safe_and_network_free(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected API call")):
            status = llm_ui_status({})
        self.assertFalse(status["configured"])
        self.assertEqual(status["error_code"], "MODEL_NOT_CONFIGURED")
        self.assertNotIn("api_key", status)
        self.assertNotIn("base_url", status)

    def test_10_source_filter_blocks_absolute_internal_paths(self):
        self.assertEqual(public_source(["data/file.csv", "C:\\Users\\person\\secret.csv"]), ["data/file.csv"])

    def test_11_default_app_renders_without_api_or_mock_claim(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected API call")):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        visible = " ".join(item.value for item in list(app.title) + list(app.markdown) + list(app.info) + list(app.warning) if isinstance(item.value, str))
        self.assertIn("Medical Insight AI", visible)
        self.assertIn(SAMPLE_WARNING, visible)
        self.assertNotIn("C:\\Users\\", visible)
        self.assertNotIn("모의 LLM 분석", visible)

    def test_12_research_sources_remain_read_only_by_web_module(self):
        source = (ROOT / "medical_insight_service" / "streamlit_app.py").read_text(encoding="utf-8")
        forbidden = ("to_csv(", "to_excel(", "unlink(", "rmtree(", "open(\"w", "open('w")
        self.assertFalse(any(token in source for token in forbidden))

    def test_13_unconfigured_chat_ui_is_disabled_and_honest(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "", "LLM_MODEL": "", "LLM_API_KEY": ""}), patch("urllib.request.urlopen", side_effect=AssertionError("unexpected API call")):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            app.sidebar.radio[0].set_value("AI 분석 챗봇").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(item.value == "LLM 연결 필요" for item in app.error))
        self.assertTrue(app.checkbox[0].disabled)
        self.assertTrue(app.chat_input[0].disabled)
        visible = " ".join(item.value for item in list(app.markdown) + list(app.error) if isinstance(item.value, str))
        self.assertIn("모의 응답을 실제 AI 분석으로 표시하지 않습니다", visible)


if __name__ == "__main__":
    unittest.main()
