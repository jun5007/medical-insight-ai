"""Deterministic verification of model claims against trusted tool results."""

from __future__ import annotations

import math
from typing import Any

from jsonschema import Draft202012Validator

from .tool_schemas import MODEL_RESPONSE_SCHEMA

_RESPONSE_VALIDATOR = Draft202012Validator(MODEL_RESPONSE_SCHEMA)


def _path_value(document: Any, path: str) -> Any:
    current = document
    for part in path.split("."):
        if isinstance(current, list):
            if not part.isascii() or not part.isdecimal() or (len(part) > 1 and part.startswith("0")):
                raise KeyError(path)
            current = current[int(part)]
        elif isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise KeyError(path)
    return current


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        try:
            return (math.isfinite(left) and math.isfinite(right)
                    and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12))
        except OverflowError:
            return False
    return left == right


def required_claim_paths(result: dict[str, Any]) -> list[str]:
    if result.get("status") != "ok":
        return []
    tool = result.get("tool_name")
    if tool == "query_metric":
        return ["data.value", "metric", "unit", "data.region", "data.year_month"]
    if tool == "compare_regions":
        paths = [f"data.summary.{index}.value" for index in range(len(result["data"]["summary"]))]
        paths.extend(["metric", "unit", "filters.start_year", "filters.end_year", "filters.operation"])
        for index in range(len(result["data"]["summary"])):
            paths.extend([
                f"data.summary.{index}.region", f"data.summary.{index}.operation",
            ])
        return paths
    if tool == "trend_analysis":
        return [
            "data.first_value", "data.last_value", "data.total_change", "metric", "unit",
            "filters.region", "data.period.start", "data.period.end",
        ]
    if tool == "prediction_error":
        return [
            "data.actual", "data.prediction", "data.residual", "metric", "unit", "data.region",
            "data.target_month", "data.residual_definition", "data.prediction_kind", "data.is_new_prediction",
        ]
    if tool == "anomaly_lookup":
        return [
            "data.anomaly_level", "data.actual", "data.prediction", "data.residual_actual_minus_prediction",
            "data.interval_90.lower", "data.interval_90.upper",
            "data.interval_95.lower", "data.interval_95.upper",
            "metric", "unit", "data.region", "data.target_month",
        ]
    return []


def validate_model_payload(payload: Any, tool_results: list[dict[str, Any]]) -> dict[str, Any]:
    validation = {
        "status": "passed",
        "scope": "구조화 claims와 도구 결과의 지역·기간·지표·수치·단위·출처 추적 검증",
        "free_text_fully_verified": False,
        "unverified_scope": [
            "자연어 문장과 claims 사이의 의미 일치",
            "인과관계·임상 해석 등 자유서술 주장",
            "claims에 제출되지 않은 자연어 본문의 수치",
        ],
        "checked_claims": 0,
        "required_claims": 0,
        "errors": [],
    }
    required_keys = {"status", "answer", "claims", "warnings", "error"}
    if not isinstance(payload, dict) or set(payload) != required_keys or not _RESPONSE_VALIDATOR.is_valid(payload):
        validation["errors"].append("모델 응답의 구조화 스키마가 올바르지 않습니다.")
    if validation["errors"]:
        validation["status"] = "failed"
        return validation
    if payload["status"] == "ok" and not any(result.get("status") == "ok" for result in tool_results):
        validation["errors"].append("도구 근거 없이 status=ok 응답을 생성할 수 없습니다.")
    observed_claims: dict[tuple[int, str], Any] = {}
    for claim in payload["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"tool_index", "path", "value"}:
            validation["errors"].append("claim 스키마가 올바르지 않습니다.")
            continue
        index, path = claim["tool_index"], claim["path"]
        if not isinstance(index, int) or isinstance(index, bool) or not isinstance(path, str):
            validation["errors"].append("claim의 tool_index 또는 path가 올바르지 않습니다.")
            continue
        if not 0 <= index < len(tool_results):
            validation["errors"].append(f"존재하지 않는 tool_index입니다: {index}")
            continue
        try:
            expected = _path_value(tool_results[index], path)
        except (KeyError, IndexError, ValueError):
            validation["errors"].append(f"도구 결과에 없는 경로입니다: {path}")
            continue
        if not _equal(expected, claim["value"]):
            validation["errors"].append(f"도구 결과와 일치하지 않는 claim입니다: tool[{index}].{path}")
            continue
        if (index, path) in observed_claims:
            validation["errors"].append(f"중복 claim입니다: tool[{index}].{path}")
            continue
        observed_claims[(index, path)] = claim["value"]
        validation["checked_claims"] += 1
    required: list[tuple[int, str]] = []
    for index, result in enumerate(tool_results):
        required.extend((index, path) for path in required_claim_paths(result))
    validation["required_claims"] = len(required)
    missing = [(index, path) for index, path in required if (index, path) not in observed_claims]
    for index, path in missing:
        validation["errors"].append(f"필수 수치 claim이 없습니다: tool[{index}].{path}")
    if validation["errors"]:
        validation["status"] = "failed"
    return validation


def build_final_result(
    question: str,
    payload: Any,
    selected_tools: list[str],
    tool_results: list[dict[str, Any]],
    validation: dict[str, Any],
) -> dict[str, Any]:
    sources: list[Any] = []
    warnings: list[str] = []
    for result in tool_results:
        source = result.get("source_file")
        if isinstance(source, list):
            sources.extend(source)
        elif source:
            sources.append(source)
        warnings.extend(result.get("warnings") or [])
    if validation["status"] == "passed":
        warnings.extend(payload["warnings"])
    warnings.append("검증 통과는 구조화 claims에 한정되며 자연어 자유서술 전체의 사실성을 보증하지 않습니다.")
    sources = list(dict.fromkeys(sources))
    warnings = list(dict.fromkeys(warnings))
    if validation["status"] != "passed":
        return {
            "status": "error",
            "question": question,
            "answer": "LLM 설명의 구조화 수치가 실제 분석 도구 결과와 일치하지 않아 답변을 차단했습니다.",
            "selected_tools": selected_tools,
            "filters": [item.get("filters", {}) for item in tool_results],
            "verified_data": tool_results,
            "sources": sources,
            "warnings": warnings,
            "validation": validation,
            "error": {"code": "ANSWER_VALIDATION_FAILED", "message": "구조화 claim 검증에 실패했습니다."},
        }
    return {
        "status": payload["status"],
        "question": question,
        "answer": payload["answer"],
        "selected_tools": selected_tools,
        "filters": [item.get("filters", {}) for item in tool_results],
        "verified_data": tool_results,
        "sources": sources,
        "warnings": warnings,
        "validation": validation,
        "error": payload.get("error"),
    }
