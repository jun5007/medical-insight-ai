"""Strict JSON schemas for the five allowlisted analysis tools."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .tools import METRICS, REGION_ALIASES


REGIONS = sorted(set(REGION_ALIASES) | set(REGION_ALIASES.values()))
METRIC_NAMES = sorted(METRICS)


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _region(description: str = "대한민국 시도명 또는 지원 축약명") -> dict[str, Any]:
    return {"type": "string", "enum": REGIONS, "description": description}


def _metric() -> dict[str, Any]:
    return {"type": "string", "enum": METRIC_NAMES, "description": "METRICS에 등록된 단일 지표명"}


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "query_metric": {
        "description": "2018~2025의 한 지역·연도·월에서 가상 데이터의 지표 한 값을 조회한다.",
        "parameters": _object({
            "region": _region(),
            "year": {"type": "integer", "minimum": 2018, "maximum": 2025},
            "month": {"type": "integer", "minimum": 1, "maximum": 12},
            "metric": _metric(),
        }),
    },
    "compare_regions": {
        "description": "같은 기간·같은 지표로 둘 이상의 지역을 비교한다. 비율 지표 합계는 금지된다.",
        "parameters": _object({
            "regions": {"type": "array", "items": _region(), "minItems": 2, "uniqueItems": True},
            "start_year": {"type": "integer", "minimum": 2018, "maximum": 2025},
            "end_year": {"type": "integer", "minimum": 2018, "maximum": 2025},
            "metric": _metric(),
            "operation": {"type": ["string", "null"], "enum": ["mean", "sum", "min", "max", "latest", None],
                          "description": "null이면 mean"},
        }),
    },
    "trend_analysis": {
        "description": "특정 지역 지표의 월별 값, 전월 증감량과 안전한 증감률을 조회한다.",
        "parameters": _object({
            "region": _region(),
            "metric": _metric(),
            "start_year": {"type": ["integer", "null"], "minimum": 2018, "maximum": 2025,
                           "description": "null이면 2018"},
            "end_year": {"type": ["integer", "null"], "minimum": 2018, "maximum": 2025,
                         "description": "null이면 2025"},
        }),
    },
    "prediction_error": {
        "description": "저장된 2025 가상 예측의 실제값·예측값·잔차를 조회한다. 신규 예측을 만들지 않는다.",
        "parameters": _object({
            "region": _region(),
            "year": {"type": "integer", "enum": [2025]},
            "month": {"type": "integer", "minimum": 1, "maximum": 12},
            "include_region_metrics": {"type": ["boolean", "null"], "description": "null이면 true"},
        }),
    },
    "anomaly_lookup": {
        "description": "저장된 2025 예상범위 이탈 Level 0~3과 근거를 조회한다. 의료 위험 판정이 아니다.",
        "parameters": _object({
            "region": _region(),
            "year": {"type": "integer", "enum": [2025]},
            "month": {"type": "integer", "minimum": 1, "maximum": 12},
        }),
    },
}


MODEL_RESPONSE_SCHEMA = _object({
    "status": {"type": "string", "enum": ["ok", "needs_clarification", "unsupported", "error"]},
    "answer": {"type": "string"},
    "claims": {
        "type": "array",
        "items": _object({
            "tool_index": {"type": "integer", "minimum": 0},
            "path": {"type": "string"},
            "value": {"type": ["string", "number", "integer", "boolean", "null"]},
        }),
    },
    "warnings": {"type": "array", "items": {"type": "string"}},
    "error": {
        "anyOf": [
            _object({"code": {"type": "string"}, "message": {"type": "string"}}),
            {"type": "null"},
        ]
    },
})


FINAL_RESULT_SCHEMA = _object({
    "status": {"type": "string"},
    "question": {"type": "string"},
    "answer": {"type": "string"},
    "selected_tools": {"type": "array", "items": {"type": "string"}},
    "filters": {"type": "array", "items": {"type": "object"}},
    "verified_data": {"type": "array", "items": {"type": "object"}},
    "sources": {"type": "array"},
    "warnings": {"type": "array", "items": {"type": "string"}},
    "validation": {"type": "object"},
    "error": {"type": ["object", "null"]},
    "runtime": {"type": "object"},
})


def chat_completion_tools() -> list[dict[str, Any]]:
    """Return OpenAI-compatible Chat Completions function definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": deepcopy(spec["parameters"]),
                "strict": True,
            },
        }
        for name, spec in TOOL_SCHEMAS.items()
    ]


def model_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "medical_insight_answer",
            "strict": True,
            "schema": deepcopy(MODEL_RESPONSE_SCHEMA),
        },
    }
