"""Offline-first evaluation helpers for future real-LLM validation.

This module never creates a provider.  Only run_cases() sends questions, and only
through the agent that the caller passes in.  Everything else is offline: it checks
the stored ground truth with the allowlisted Python tools and scores externally
supplied evaluation records while keeping tool selection, arguments, numeric
accuracy, and verification success as separate measures.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from statistics import mean, median
from typing import Any

from .dispatcher import ToolDispatcher, validate_arguments
from .tools import REGION_ALIASES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = PROJECT_ROOT / "evaluation/llm_eval_cases.json"
RECOMMENDED_INITIAL_QUESTIONS = 3
RECOMMENDED_INITIAL_REQUESTS = 9
FULL_EVALUATION_QUESTIONS = 32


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
        raise ValueError(f"평가 정답 파일에는 정확히 {FULL_EVALUATION_QUESTIONS}개 case가 필요합니다.")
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


def _same_arguments(left: Any, right: Any) -> bool:
    """지역 표기만 다른 인수(서울, 서울특별시)는 같은 것으로 본다. 비교 지역의 순서도 보지 않는다."""
    def canonical(arguments: Any) -> Any:
        if not isinstance(arguments, dict):
            return arguments
        cleaned = dict(arguments)
        if isinstance(cleaned.get("region"), str):
            cleaned["region"] = REGION_ALIASES.get(cleaned["region"], cleaned["region"])
        if isinstance(cleaned.get("regions"), list):
            cleaned["regions"] = sorted(REGION_ALIASES.get(item, item) for item in cleaned["regions"])
        return cleaned
    return canonical(left) == canonical(right)


def _rate(successes: int, total: int) -> float | None:
    return successes / total if total else None


def _numbers(document: Any):
    if isinstance(document, dict):
        document = list(document.values())
    if isinstance(document, list):
        for item in document:
            yield from _numbers(item)
    elif isinstance(document, (int, float)) and not isinstance(document, bool):
        yield abs(float(document))


def text_numbers_supported(answer: str, tool_results: list[dict[str, Any]]) -> bool:
    """답변 문장의 소수가 모두 도구 결과를 반올림한 값인지 본다. 정수와 부호는 보지 않는다."""
    known = list(_numbers(tool_results))
    for token in re.findall(r"\d[\d,]*\.\d+", answer):
        value = float(token.replace(",", ""))
        half_unit = 0.5 * 10 ** -len(token.split(".")[1])
        if not any(abs(value - number) <= half_unit + 1e-9 for number in known):
            return False
    return True


# Numerical mention coverage is deliberately separate from the historical answer proxy.
# A matching token is not evidence of the correct label, unit, region or meaning.
_MENTION = re.compile(r"(?<![\d.,+−-])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|[,.]\d)")


def expected_numeric_mentions(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """Check whether expected data values actually appear in visible answer text.

    Signed values are not converted to absolute magnitudes. Operational counts
    (row_count and metric sample size n) are not mandatory prose. Integer
    tokens match exactly; decimals may be rounded to their displayed precision.
    This is a coverage diagnostic, not semantic factuality or a clinical score.
    """
    expected = {path: float(value) for path, value in case.get("expected_facts", {}).items()
                if path.startswith("data.") and not path.endswith(".n")
                and isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value)}
    # Remove date spans: a year/month must not satisfy a numeric result.
    normalized = re.sub(r"(?<!\d)20\d{2}\s*(?:[-./년]\s*\d{1,2}(?:월)?|년)", " ", answer)
    tokens = [m.group().replace(",", "").replace("−", "-") for m in _MENTION.finditer(normalized)]
    def present(value: float) -> bool:
        for token in tokens:
            candidate = float(token)
            if "." not in token:
                if candidate == value:
                    return True
                continue
            # Prevent sign reversals even for small rounded values.
            if value and (candidate < 0) != (value < 0):
                continue
            half = 0.5 * 10 ** -len(token.split(".")[1])
            if abs(candidate - value) <= half + 1e-12:
                return True
        return False
    missing = [path for path, value in expected.items() if not present(value)]
    return {"expected_count": len(expected), "mentioned_count": len(expected) - len(missing),
            "missing_paths": missing}


def facts_match(case: dict[str, Any], tool_results: list[dict[str, Any]]) -> bool:
    """기대한 도구의 결과에 정답 수치가 모두 들어 있는지 본다."""
    for result in tool_results:
        if result.get("status") != "ok" or result.get("tool_name") != case["expected_tool"]:
            continue
        try:
            if all(_equal(_path_value(result, path), expected, float(case.get("tolerance", 0.0)))
                   for path, expected in case["expected_facts"].items()):
                return True
        except (KeyError, IndexError, ValueError, TypeError):
            continue
    return False


def classify_answer(case: dict[str, Any], result: dict[str, Any]) -> str:
    """correct: 맞는 답, wrong: 화면에 나간 틀린 답, no_answer: 차단·오류·불필요한 거절."""
    if not case.get("expected_tool"):
        if result.get("status") == "ok":
            return "wrong"
        return "correct" if result.get("status") == case["expected_status"] else "no_answer"
    if result.get("status") != "ok":
        return "no_answer"
    answer = result.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return "no_answer"
    tool_results = result.get("verified_data") or []
    supported = text_numbers_supported(answer, tool_results)
    return "correct" if supported and facts_match(case, tool_results) else "wrong"


class _RecordingProvider:
    """모델이 고른 도구 인수를 채점용으로 남긴다."""

    def __init__(self, provider: Any):
        self.provider = provider
        self.calls: list[Any] = []

    def complete(self, messages, tools, response_format):
        reply = self.provider.complete(messages, tools, response_format)
        self.calls.extend(reply.tool_calls)
        return reply


def run_cases(agent: Any, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """질문을 한 번씩 보내고 score_evaluation용 기록을 만든다. 요청 상한에 닿으면 멈춘다."""
    by_id = {case["id"]: case for case in load_eval_cases()}
    original, records = agent.provider, []
    try:
        for case in cases:
            agent.last_filters = {}
            if setup := case.get("conversation_setup"):
                before = by_id[setup["preceding_case_id"]]
                previous = ToolDispatcher(max_calls=1).dispatch(before["expected_tool"], before["expected_arguments"])
                agent.last_filters = dict(previous["filters"])
            agent.provider = recorder = _RecordingProvider(original)
            result = agent.run(case["question"])
            code = (result.get("error") or {}).get("code")
            if code == "MODEL_REQUEST_LIMIT_EXCEEDED":
                break
            arguments = None
            if len(recorder.calls) == 1:
                arguments, _ = validate_arguments(recorder.calls[0].name, recorder.calls[0].arguments)
            records.append({
                "case_id": case["id"],
                "outcome": classify_answer(case, result),
                "selected_tools": result["selected_tools"],
                "tool_arguments": arguments,
                "structured_output_valid": result["validation"]["status"] != "not_run",
                "numeric_match": bool(case.get("expected_tool")) and facts_match(case, result["verified_data"]),
                "numeric_mention_coverage": expected_numeric_mentions(case, result.get("answer") or ""),
                "latency_ms": result["runtime"]["latency_ms"],
                "usage": result["runtime"]["usage"],
                "estimated_cost_usd": result["runtime"]["estimated_cost_usd"],
                "final_result": result,
            })
    finally:
        agent.provider = original
    return records


def score_evaluation(cases: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score already captured runs; this function does not call an LLM.

    A record has case_id, selected_tools, tool_arguments, final_result,
    structured_output_valid, numeric_match, latency_ms, usage and optionally
    injected_numeric_error.  A safely returned error is not counted as a
    correct tool or numeric answer for a tool-backed case.
    """
    case_by_id = {case["id"]: case for case in cases}
    if len(case_by_id) != len(cases):
        raise ValueError("Duplicate planned case ID")
    record_by_id = {}
    for record in records:
        case_id = record["case_id"]
        if case_id not in case_by_id:
            raise ValueError(f"Unknown evaluation case ID: {case_id}")
        if case_id in record_by_id:
            raise ValueError(f"Duplicate evaluation record: {case_id}")
        if record.get("outcome") not in (None, "correct", "wrong", "no_answer"):
            raise ValueError(f"Invalid evaluation outcome: {case_id}")
        record_by_id[case_id] = record
    tool_selection_ok = tool_argument_ok = numeric_ok = 0
    tool_total = numeric_total = 0
    mention_expected = mention_found = mention_cases = 0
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
            if _same_arguments(record.get("tool_arguments"), case.get("expected_arguments")) and verified_tool_result:
                tool_argument_ok += 1
            if record.get("numeric_match") is True and result.get("validation", {}).get("status") == "passed":
                numeric_ok += 1
        elif not selected:
            tool_selection_ok += 1

        if (coverage := record.get("numeric_mention_coverage")) is not None:
            mention_cases += 1
            mention_expected += coverage["expected_count"]
            mention_found += coverage["mentioned_count"]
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
    outcomes = [record["outcome"] for record in record_by_id.values() if record.get("outcome")]
    return {
        "planned_case_count": len(cases),
        "record_count": total,
        "unexecuted_case_count": len(cases) - total,
        "execution_coverage": _rate(total, len(cases)),
        "scored_answer_count": len(outcomes),
        "answer_scoring_coverage": _rate(len(outcomes), len(cases)),
        "evaluation_complete": bool(cases) and len(outcomes) == len(cases),
        "answer_accuracy_is_automatic_proxy": True,
        "answer_accuracy": _rate(outcomes.count("correct"), len(outcomes)),
        "wrong_answer_rate": _rate(outcomes.count("wrong"), len(outcomes)),
        "no_answer_rate": _rate(outcomes.count("no_answer"), len(outcomes)),
        "tool_selection_accuracy": _rate(tool_selection_ok, total),
        "tool_argument_accuracy": _rate(tool_argument_ok, tool_total),
        "unsupported_handling_accuracy": _rate(unsupported_ok, unsupported_total),
        "ambiguity_clarification_accuracy": _rate(ambiguous_ok, ambiguous_total),
        "structured_output_validity_rate": _rate(structured_ok, total),
        "numeric_accuracy": _rate(numeric_ok, numeric_total),
        "numeric_mention_coverage": _rate(mention_found, mention_expected),
        "numeric_mention_expected_count": mention_expected,
        "numeric_mention_evaluated_cases": mention_cases,
        "wrong_number_block_rate": _rate(injected_blocked, injected_total),
        "verified_answer_rate": _rate(verified_ok, total),
        "mean_latency_ms": mean(latencies) if latencies else None,
        "median_latency_ms": median(latencies) if latencies else None,
        "usage": usage,
        "estimated_cost_usd": estimated_cost if cost_observations else None,
        "cost_is_estimate": True,
    }
