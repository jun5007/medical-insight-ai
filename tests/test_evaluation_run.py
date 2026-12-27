from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from medical_insight_service import MedicalInsightAgent, ModelReply, ToolCall, load_eval_cases, score_evaluation
from medical_insight_service.evaluation import classify_answer, run_cases, text_numbers_supported
from medical_insight_service.validation import _path_value, required_claim_paths

ROOT = Path(__file__).resolve().parents[1]


class ScriptedProvider:
    """평가 질문의 정답대로 행동하는 모의 LLM. answer와 region으로 오류를 넣는다."""

    def __init__(self, cases, answer="검증된 답변입니다.", region=None):
        self.cases = {case["question"]: case for case in cases}
        self.answer, self.region = answer, region

    def complete(self, messages, tools, response_format):
        case = self.cases[messages[1]["content"]]
        if case["expected_tool"] and messages[-1]["role"] != "tool":
            arguments = dict(case["expected_arguments"])
            if self.region:
                arguments["region"] = self.region
            return ModelReply(tool_calls=[ToolCall("call-1", case["expected_tool"], json.dumps(arguments))])
        claims, status = [], case["expected_status"]
        if case["expected_tool"]:
            result = json.loads(messages[-1]["content"])
            claims = [{"tool_index": 0, "path": path, "value": _path_value(result, path)}
                      for path in required_claim_paths(result)]
        return ModelReply(content=json.dumps(
            {"status": status, "answer": self.answer, "claims": claims, "warnings": [], "error": None}))


class EvaluationRunTest(unittest.TestCase):
    def setUp(self):
        self.cases = load_eval_cases()

    def score(self, cases, **options):
        agent = MedicalInsightAgent(ScriptedProvider(self.cases, **options), max_session_requests=100)
        records = run_cases(agent, cases)
        return score_evaluation(cases, records), records

    def test_perfect_model_scores_one(self):
        metrics, records = self.score(self.cases)
        self.assertEqual(len(records), 32)
        for key in ("answer_accuracy", "tool_selection_accuracy", "tool_argument_accuracy", "numeric_accuracy"):
            self.assertEqual(metrics[key], 1.0, key)
        self.assertEqual(metrics["wrong_answer_rate"], 0.0)

    def test_wrong_region_passes_claim_check_but_counts_as_wrong(self):
        metrics, records = self.score(self.cases[:1], region="부산")
        self.assertEqual(records[0]["final_result"]["status"], "ok")
        self.assertEqual(metrics["wrong_answer_rate"], 1.0)
        self.assertEqual(metrics["numeric_accuracy"], 0.0)

    def test_official_region_name_is_the_same_argument(self):
        metrics, _ = self.score(self.cases[:1], region="서울특별시")
        self.assertEqual(metrics["tool_argument_accuracy"], 1.0)
        metrics, _ = self.score(self.cases[:1], region="부산")
        self.assertEqual(metrics["tool_argument_accuracy"], 0.0)

    def test_wrong_number_in_text_counts_as_wrong(self):
        metrics, _ = self.score(self.cases[:1], answer="사용량은 9.99입니다.")
        self.assertEqual(metrics["wrong_answer_rate"], 1.0)

    def test_request_limit_stops_and_keeps_finished_records(self):
        agent = MedicalInsightAgent(ScriptedProvider(self.cases), max_session_requests=3)
        self.assertEqual(len(run_cases(agent, self.cases[:3])), 1)

    def test_text_numbers_allow_rounding_only(self):
        results = [{"data": {"value": 7.966102, "change": -0.149852}}]
        self.assertTrue(text_numbers_supported("2024년 1월 7.97, 0.15 감소", results))
        self.assertFalse(text_numbers_supported("7.98입니다", results))

    def test_unanswerable_question(self):
        case = next(case for case in self.cases if case["expected_status"] == "unsupported")
        self.assertEqual(classify_answer(case, {"status": "ok"}), "wrong")
        self.assertEqual(classify_answer(case, {"status": "unsupported"}), "correct")
        self.assertEqual(classify_answer(case, {"status": "error"}), "no_answer")

    def test_partial_run_reports_coverage_not_full_accuracy(self):
        records = [{"case_id": self.cases[0]["id"], "outcome": "correct"}]
        metrics = score_evaluation(self.cases[:3], records)
        self.assertEqual(metrics["planned_case_count"], 3)
        self.assertEqual(metrics["record_count"], 1)
        self.assertEqual(metrics["unexecuted_case_count"], 2)
        self.assertAlmostEqual(metrics["execution_coverage"], 1 / 3)
        self.assertAlmostEqual(metrics["answer_scoring_coverage"], 1 / 3)
        self.assertFalse(metrics["evaluation_complete"])
        self.assertTrue(metrics["answer_accuracy_is_automatic_proxy"])
        self.assertEqual(metrics["answer_accuracy"], 1.0)

    def test_empty_and_unscored_runs_are_not_complete(self):
        self.assertIsNone(score_evaluation(self.cases, [])["answer_accuracy"])
        metrics = score_evaluation(self.cases[:1], [{"case_id": self.cases[0]["id"]}])
        self.assertEqual(metrics["execution_coverage"], 1.0)
        self.assertEqual(metrics["answer_scoring_coverage"], 0.0)
        self.assertFalse(metrics["evaluation_complete"])

    def test_duplicate_unknown_and_invalid_records_are_rejected(self):
        item = {"case_id": self.cases[0]["id"], "outcome": "correct"}
        for records in ([item, item], [{"case_id": "unknown"}], [item | {"outcome": "invalid"}]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                score_evaluation(self.cases, records)
        with self.assertRaises(ValueError):
            score_evaluation([self.cases[0], self.cases[0]], [])

    def test_empty_tool_backed_answer_is_not_correct(self):
        self.assertEqual(classify_answer(self.cases[0], {"status": "ok", "answer": "  "}), "no_answer")

    def test_script_does_not_call_api_by_default(self):
        done = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/run_llm_evaluation.py")],
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("API를 호출하지 않았습니다", done.stdout)


if __name__ == "__main__":
    unittest.main()
