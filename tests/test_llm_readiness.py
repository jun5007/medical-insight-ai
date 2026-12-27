"""Offline readiness checks. No test may reach the network."""

from __future__ import annotations

import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from streamlit.testing.v1 import AppTest

from medical_insight_service.agent import MedicalInsightAgent
from medical_insight_service.evaluation import (
    EvaluationBudget, load_eval_cases, score_evaluation, validate_ground_truth,
)
from medical_insight_service.llm_provider import (
    ModelReply, OpenAICompatibleProvider, ProviderConfig, ProviderError,
    build_chat_completion_payload, estimate_cost_usd, parse_chat_completion,
)
from medical_insight_service.tool_schemas import chat_completion_tools, model_response_format
from medical_insight_service.validation import required_claim_paths
from medical_insight_service.tools import prediction_error


ROOT = Path(__file__).resolve().parents[1]


class FixedReplyProvider:
    provider_name = "offline_mock"

    def __init__(self, reply: ModelReply):
        self.reply = reply
        self.calls = 0

    def complete(self, messages, tools, response_format):
        self.calls += 1
        return self.reply


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        self.env = {
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-5.4-mini",
            "LLM_API_KEY": "test-only-not-real",
        }

    def test_01_openai_defaults_and_secret_repr(self):
        config = ProviderConfig.from_environment(self.env)
        self.assertTrue(config.configured)
        self.assertEqual(config.base_url, "https://api.openai.com/v1")
        self.assertEqual(config.max_completion_tokens, 1200)
        self.assertEqual(config.reasoning_effort, "none")
        self.assertNotIn(self.env["LLM_API_KEY"], repr(config))

    def test_02_offline_wire_payload_matches_chat_completions_contract(self):
        config = ProviderConfig.from_environment(self.env)
        messages = [{"role": "developer", "content": "rules"}, {"role": "user", "content": "question"}]
        payload = build_chat_completion_payload(config, messages, chat_completion_tools(), model_response_format())
        self.assertEqual(payload["model"], "gpt-5.4-mini")
        self.assertEqual(payload["max_completion_tokens"], 1200)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        for tool in payload["tools"]:
            self.assertTrue(tool["function"]["strict"])
            schema = tool["function"]["parameters"]
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["properties"]), set(schema["required"]))

    def test_03_response_parses_tool_id_usage_and_metadata(self):
        body = {
            "id": "chatcmpl-offline",
            "model": "gpt-5.4-mini-2026-03-17",
            "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "refusal": None,
                "tool_calls": [{"id": "call-1", "type": "function", "function": {
                    "name": "query_metric", "arguments": '{"region":"서울","year":2024,"month":1,"metric":"patient_count"}'
                }}]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                      "prompt_tokens_details": {"cached_tokens": 40},
                      "completion_tokens_details": {"reasoning_tokens": 5}},
        }
        reply = parse_chat_completion(body)
        self.assertEqual(reply.tool_calls[0].call_id, "call-1")
        self.assertEqual(reply.finish_reason, "tool_calls")
        self.assertEqual(reply.usage["cached_prompt_tokens"], 40)
        self.assertEqual(reply.usage["reasoning_tokens"], 5)

    def test_04_refusal_and_incomplete_output_are_blocked(self):
        refusal = MedicalInsightAgent(FixedReplyProvider(ModelReply(refusal="cannot", finish_reason="stop"))).run("질문")
        incomplete = MedicalInsightAgent(FixedReplyProvider(ModelReply(content="{", finish_reason="length"))).run("질문")
        self.assertEqual(refusal["error"]["code"], "LLM_REFUSAL")
        self.assertEqual(incomplete["error"]["code"], "LLM_OUTPUT_INCOMPLETE")
        self.assertEqual(refusal["validation"]["status"], "not_run")

    def test_05_http_errors_are_specific_and_never_retried(self):
        config = ProviderConfig.from_environment(self.env)
        provider = OpenAICompatibleProvider(config)
        expected = {401: "LLM_AUTHENTICATION_ERROR", 403: "LLM_PERMISSION_ERROR",
                    429: "LLM_RATE_LIMITED", 500: "LLM_SERVER_ERROR"}
        for status, code in expected.items():
            with self.subTest(status=status):
                error = HTTPError("https://api.openai.com/v1/chat/completions", status, "offline", {}, io.BytesIO(b"{}"))
                with patch("medical_insight_service.llm_provider.urlopen", side_effect=error) as mocked:
                    with self.assertRaises(ProviderError) as raised:
                        provider.complete([], [], None)
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(mocked.call_count, 1)

    def test_06_session_request_limit_stops_automatic_calls(self):
        payload = {"status": "needs_clarification", "answer": "기간을 알려주세요.", "claims": [], "warnings": [], "error": None}
        provider = FixedReplyProvider(ModelReply(content=json.dumps(payload, ensure_ascii=False), finish_reason="stop"))
        agent = MedicalInsightAgent(provider, max_session_requests=1)
        self.assertEqual(agent.run("첫 질문")["status"], "needs_clarification")
        second = agent.run("두 번째 질문")
        self.assertEqual(second["error"]["code"], "MODEL_REQUEST_LIMIT_EXCEEDED")
        self.assertEqual(provider.calls, 1)

    def test_07_reported_usage_cost_is_estimate(self):
        usage = {"prompt_tokens": 1000, "cached_prompt_tokens": 200,
                 "completion_tokens": 500, "reasoning_tokens": 100, "total_tokens": 1500}
        expected = (800 * 0.75 + 200 * 0.075 + 500 * 4.50) / 1_000_000
        self.assertAlmostEqual(estimate_cost_usd("gpt-5.4-mini", usage), expected)
        self.assertIsNone(estimate_cost_usd("unknown-model", usage))

    def test_08_evaluation_file_has_32_offline_ground_truth_cases(self):
        cases = load_eval_cases()
        report = validate_ground_truth(cases)
        self.assertEqual(len(cases), 32)
        self.assertEqual(len({case["question"] for case in cases}), 32)
        self.assertEqual(report["status"], "passed", report["errors"])
        self.assertEqual(report["tool_case_count"], 22)
        self.assertEqual(report["non_tool_case_count"], 10)

    def test_09_followup_case_retains_prior_context(self):
        case = next(item for item in load_eval_cases() if item["id"] == "Q08_CONTEXT_FOLLOWUP")
        self.assertEqual(case["conversation_setup"]["preceding_case_id"], "Q01_SINGLE_METRIC")
        self.assertEqual(case["expected_arguments"]["month"], 2)
        self.assertEqual(case["expected_arguments"]["region"], "서울")

    def test_10_required_claims_bind_context_unit_and_roles(self):
        result = prediction_error("대전", 2025, 2, include_region_metrics=False)
        paths = required_claim_paths(result)
        for path in ("unit", "data.region", "data.target_month", "data.actual", "data.prediction",
                     "data.residual", "data.residual_definition", "data.is_new_prediction"):
            self.assertIn(path, paths)

    def test_11_evaluation_metrics_remain_separate(self):
        cases = load_eval_cases()
        record = {
            "case_id": "Q01_SINGLE_METRIC", "selected_tools": ["query_metric"],
            "tool_arguments": cases[0]["expected_arguments"], "structured_output_valid": True,
            "numeric_match": False, "latency_ms": 100, "usage": {"total_tokens": 10},
            "final_result": {"status": "error", "selected_tools": ["query_metric"],
                             "verified_data": [{"status": "error"}],
                             "validation": {"status": "failed"},
                             "error": {"code": "SAFE_ERROR"}},
        }
        metrics = score_evaluation(cases, [record])
        self.assertEqual(metrics["tool_selection_accuracy"], 0.0)
        self.assertEqual(metrics["tool_argument_accuracy"], 0.0)
        self.assertEqual(metrics["numeric_accuracy"], 0.0)
        self.assertEqual(metrics["structured_output_validity_rate"], 1.0)

    def test_12_budget_blocks_large_unapproved_evaluation(self):
        budget = EvaluationBudget()
        budget.validate(3, 9)
        with self.assertRaises(ValueError):
            budget.validate(12, 36)

    def test_13_no_network_call_in_readiness_suite(self):
        with patch("medical_insight_service.llm_provider.urlopen", side_effect=AssertionError("network forbidden")):
            self.assertEqual(validate_ground_truth()["status"], "passed")
            ProviderConfig.from_environment({})

    def test_14_streamlit_shows_safe_provider_error(self):
        error = HTTPError("https://api.openai.com/v1/chat/completions", 401, "offline", {}, io.BytesIO(b"{}"))
        with patch.dict("os.environ", self.env | {"LLM_BASE_URL": ""}), \
                patch("medical_insight_service.llm_provider.urlopen", side_effect=error) as mocked:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            app.sidebar.radio[0].set_value("AI 분석 챗봇").run(timeout=30)
            app.checkbox[0].set_value(True).run(timeout=30)
            app.chat_input[0].set_value("2024년 1월 서울의 사용량을 알려줘.").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        visible = " ".join(item.value for item in app.markdown if isinstance(item.value, str))
        self.assertIn("LLM API 인증에 실패했습니다", visible)
        self.assertEqual(mocked.call_count, 1)


if __name__ == "__main__":
    unittest.main()
