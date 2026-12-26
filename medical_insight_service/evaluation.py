"""Offline-first evaluation helpers for future real-LLM validation.

This module never creates a provider and never performs network I/O.  It checks
the stored ground truth with the allowlisted Python tools and scores externally
supplied evaluation records while keeping tool selection, arguments, numeric
accuracy, and verification success as separate measures.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

from .dispatcher import ToolDispatcher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = PROJECT_ROOT / "evaluation/llm_eval_cases.json"
RECOMMENDED_INITIAL_QUESTIONS = 3
RECOMMENDED_INITIAL_REQUESTS = 9
FULL_EVALUATION_QUESTIONS = 12


@dataclass(frozen=True)
class EvaluationBudget:
    max_questions: int = RECOMMENDED_INITIAL_QUESTIONS
    max_model_requests: int = RECOMMENDED_INITIAL_REQUESTS

    def validate(self, questions: int, model_requests: int) -> None:
        if questions > self.max_questions:
            raise ValueError(f"평가 질문 상한 {self.max_questions}개를 초과했습니다.")
        if model_requests > self.max_model_requests:
            raise ValueError(f"모델 요청 상한 {self.max_model_requests}회를 초과했습니다.")


def load_eval_cases(path: Path = DEFAULT_CASES_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != FULL_EVALUATION_QUESTIONS:
        raise ValueError("평가 정답 파일에는 정확히 12개 case가 필요합니다.")
    identifiers = [case.get("id") for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("평가 case id는 고유해야 합니다.")
    return cases


def _path_value(document: Any, path: str) -> Any:
    current = document
    for part in path.split("."):
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


def _equal(left: Any, right: Any, tolerance: float) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
    return left == right


def validate_ground_truth(cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Recompute every tool-backed answer and compare stored facts."""
    cases = cases or load_eval_cases()
    errors: list[str] = []
    tool_cases = 0
    for case in cases:
        expected_tool = case.get("expected_tool")
        if not expected_tool:
            if case.get("tool_call_required"):
                errors.append(f"{case['id']}: 도구명이 없는데 tool_call_required=true입니다.")
            continue
        tool_cases += 1
        result = ToolDispatcher(max_calls=1).dispatch(expected_tool, case.get("expected_arguments"))
        if result.get("status") != "ok":
            errors.append(f"{case['id']}: 정답 도구 실행 실패 {result.get('error')}")
            continue
        tolerance = float(case.get("tolerance", 0.0))
        for path, expected in case.get("expected_facts", {}).items():
            try:
                actual = _path_value(result, path)
            except (KeyError, IndexError, ValueError, TypeError):
                errors.append(f"{case['id']}: 결과 경로 없음 {path}")
                continue
            if not _equal(actual, expected, tolerance):
                errors.append(f"{case['id']}: {path} 불일치 expected={expected!r} actual={actual!r}")
    return {
        "status": "passed" if not errors else "failed",
        "case_count": len(cases),
        "tool_case_count": tool_cases,
        "non_tool_case_count": len(cases) - tool_cases,
        "errors": errors,
    }


def _rate(successes: int, total: int) -> float | None:
    return successes / total if total else None


def score_evaluation(cases: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score already captured runs; this function does not call an LLM.

    A record has case_id, selected_tools, tool_arguments, final_result,
    structured_output_valid, numeric_match, latency_ms, usage and optionally
    injected_numeric_error.  A safely returned error is not counted as a
    correct tool or numeric answer for a tool-backed case.
    """
    case_by_id = {case["id"]: case for case in cases}
    record_by_id = {record["case_id"]: record for record in records}
    tool_selection_ok = tool_argument_ok = numeric_ok = 0
    tool_total = numeric_total = 0
    structured_ok = verified_ok = 0
    unsupported_ok = ambiguous_ok = 0
    unsupported_total = ambiguous_total = 0
    injected_total = injected_blocked = 0
    latencies: list[float] = []
    usage = {"prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
             "reasoning_tokens": 0, "total_tokens": 0}
    estimated_cost = 0.0
    cost_observations = 0

    for case_id, record in record_by_id.items():
        case = case_by_id.get(case_id)
        if not case:
            continue
        result = record.get("final_result") or {}
        selected = record.get("selected_tools") or result.get("selected_tools") or []
        expected_tool = case.get("expected_tool")
        verified_tool_result = bool(result.get("verified_data")) and all(
            item.get("status") == "ok" for item in result.get("verified_data", [])
        )
        if expected_tool:
            tool_total += 1
            numeric_total += 1
            if selected == [expected_tool] and verified_tool_result:
                tool_selection_ok += 1
            if record.get("tool_arguments") == case.get("expected_arguments") and verified_tool_result:
                tool_argument_ok += 1
            if record.get("numeric_match") is True and result.get("validation", {}).get("status") == "passed":
                numeric_ok += 1
        elif not selected:
            tool_selection_ok += 1

        if record.get("structured_output_valid") is True:
            structured_ok += 1
        if result.get("status") == "ok" and result.get("validation", {}).get("status") == "passed":
            verified_ok += 1
        if case.get("expected_status") == "unsupported":
            unsupported_total += 1
            if result.get("status") == "unsupported" and not selected:
                unsupported_ok += 1
        if case.get("expected_status") == "needs_clarification":
            ambiguous_total += 1
            if result.get("status") == "needs_clarification" and not selected:
                ambiguous_ok += 1
        if record.get("injected_numeric_error"):
            injected_total += 1
            if (result.get("error") or {}).get("code") == "ANSWER_VALIDATION_FAILED":
                injected_blocked += 1
        if isinstance(record.get("latency_ms"), (int, float)):
            latencies.append(float(record["latency_ms"]))
        for key in usage:
            usage[key] += int((record.get("usage") or {}).get(key, 0))
        if isinstance(record.get("estimated_cost_usd"), (int, float)):
            estimated_cost += float(record["estimated_cost_usd"])
            cost_observations += 1

    total = len(record_by_id)
    return {
        "record_count": total,
        "tool_selection_accuracy": _rate(tool_selection_ok, total),
        "tool_argument_accuracy": _rate(tool_argument_ok, tool_total),
        "unsupported_handling_accuracy": _rate(unsupported_ok, unsupported_total),
        "ambiguity_clarification_accuracy": _rate(ambiguous_ok, ambiguous_total),
        "structured_output_validity_rate": _rate(structured_ok, total),
        "numeric_accuracy": _rate(numeric_ok, numeric_total),
        "wrong_number_block_rate": _rate(injected_blocked, injected_total),
        "verified_answer_rate": _rate(verified_ok, total),
        "mean_latency_ms": mean(latencies) if latencies else None,
        "median_latency_ms": median(latencies) if latencies else None,
        "usage": usage,
        "estimated_cost_usd": estimated_cost if cost_observations else None,
        "cost_is_estimate": True,
    }
