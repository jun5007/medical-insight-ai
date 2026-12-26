"""Allowlist dispatcher with strict argument validation and call limits."""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any, Callable

from .tool_schemas import TOOL_SCHEMAS
from .tools import anomaly_lookup, compare_regions, prediction_error, query_metric, trend_analysis


MAX_TOOL_RESULT_CHARS = 60_000
_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "query_metric": query_metric,
    "compare_regions": compare_regions,
    "trend_analysis": trend_analysis,
    "prediction_error": prediction_error,
    "anomaly_lookup": anomaly_lookup,
}
TOOL_REGISTRY = MappingProxyType(_REGISTRY)


def _dispatch_error(name: str, code: str, message: str) -> dict[str, Any]:
    return {
        "tool_name": name,
        "status": "error",
        "filters": {},
        "metric": None,
        "unit": None,
        "data": None,
        "source_file": None,
        "row_count": 0,
        "warnings": [],
        "error": {"code": code, "message": message},
    }


def _matches_type(value: Any, expected: str) -> bool:
    return {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        "null": value is None,
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
    }[expected]


def _validate_value(name: str, value: Any, schema: dict[str, Any]) -> str | None:
    expected = schema.get("type")
    expected_types = expected if isinstance(expected, list) else [expected]
    if expected and not any(_matches_type(value, item) for item in expected_types):
        return f"{name}의 자료형이 올바르지 않습니다."
    if value is None:
        return None
    if "enum" in schema and value not in schema["enum"]:
        return f"{name}은 허용값이 아닙니다."
    if isinstance(value, int) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{name}은 {schema['minimum']} 이상이어야 합니다."
        if "maximum" in schema and value > schema["maximum"]:
            return f"{name}은 {schema['maximum']} 이하여야 합니다."
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            return f"{name}의 항목 수가 부족합니다."
        if schema.get("uniqueItems") and len({json.dumps(item, sort_keys=True, ensure_ascii=False) for item in value}) != len(value):
            return f"{name}에는 중복 항목을 사용할 수 없습니다."
        item_schema = schema.get("items")
        if item_schema:
            for index, item in enumerate(value):
                if problem := _validate_value(f"{name}[{index}]", item, item_schema):
                    return problem
    return None


def validate_arguments(tool_name: str, arguments: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if tool_name not in TOOL_SCHEMAS:
        return None, _dispatch_error(tool_name, "UNKNOWN_TOOL", f"허용되지 않은 도구입니다: {tool_name}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None, _dispatch_error(tool_name, "MALFORMED_ARGUMENTS", "도구 인수가 올바른 JSON 객체가 아닙니다.")
    if not isinstance(arguments, dict):
        return None, _dispatch_error(tool_name, "MALFORMED_ARGUMENTS", "도구 인수는 JSON 객체여야 합니다.")
    schema = TOOL_SCHEMAS[tool_name]["parameters"]
    properties = schema["properties"]
    missing = [key for key in schema["required"] if key not in arguments]
    extra = [key for key in arguments if key not in properties]
    if missing:
        return None, _dispatch_error(tool_name, "MISSING_ARGUMENT", f"필수 인수가 없습니다: {', '.join(missing)}")
    if extra:
        return None, _dispatch_error(tool_name, "UNEXPECTED_ARGUMENT", f"지원하지 않는 인수입니다: {', '.join(extra)}")
    for key, value in arguments.items():
        if problem := _validate_value(key, value, properties[key]):
            return None, _dispatch_error(tool_name, "INVALID_ARGUMENT", problem)
    cleaned = dict(arguments)
    defaults = {
        "compare_regions": {"operation": "mean"},
        "trend_analysis": {"start_year": 2018, "end_year": 2025},
        "prediction_error": {"include_region_metrics": True},
    }
    for key, default in defaults.get(tool_name, {}).items():
        if cleaned.get(key) is None:
            cleaned[key] = default
    return cleaned, None


class ToolDispatcher:
    def __init__(self, max_calls: int = 3, max_result_chars: int = MAX_TOOL_RESULT_CHARS):
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        self.max_calls = max_calls
        self.max_result_chars = max_result_chars
        self.call_count = 0

    def dispatch(self, tool_name: str, arguments: Any) -> dict[str, Any]:
        if self.call_count >= self.max_calls:
            return _dispatch_error(tool_name, "TOOL_CALL_LIMIT_EXCEEDED", f"한 질문에서 도구는 최대 {self.max_calls}회 호출할 수 있습니다.")
        cleaned, error = validate_arguments(tool_name, arguments)
        if error:
            return error
        self.call_count += 1
        result = TOOL_REGISTRY[tool_name](**cleaned)
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
        if len(serialized) > self.max_result_chars:
            return _dispatch_error(
                tool_name,
                "RESULT_TOO_LARGE",
                "도구 결과가 안전한 전달 크기를 초과했습니다. 기간 또는 지역 범위를 줄여 다시 질문해 주세요.",
            )
        return result
