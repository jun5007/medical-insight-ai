"""Pure view-model helpers for the Streamlit front end.

The functions in this module never call an LLM or write to disk.  They convert
the JSON-serializable tool results into small tabular structures used by
the UI and by automated tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .llm_provider import ProviderConfig
from .tools import METRICS, REGION_ALIASES


YEARS = tuple(range(2018, 2026))
MONTHS = tuple(range(1, 13))
REGIONS = tuple(sorted(set(REGION_ALIASES.values())))

METRIC_LABELS: dict[str, str] = {
    "patient_count": "J45 환자 수",
    "visit_days": "J45 내원일 수",
    "claim_count": "J45 청구 건수",
    "total_cost": "J45 총 비용",
    "insurer_cost": "J45 보험자 부담 비용",
    "j45_patients_per_1000": "인구 1,000명당 J45 환자 수",
    "population_total": "총인구",
    "population_65plus": "65세 이상 인구",
    "elderly_ratio": "고령인구 비율",
    "R03AK_usage": "R03AK 원시 사용량(totUseQty)",
    "R03DC_usage": "R03DC 원시 사용량(totUseQty)",
    "R03AK_cost": "R03AK 비용",
    "R03DC_cost": "R03DC 비용",
    "R03AK_usage_per_1000": "인구 1,000명당 R03AK 사용량",
    "R03DC_usage_per_1000": "인구 1,000명당 R03DC 사용량",
    "R03AK_usage_per_patient": "J45 환자 수 대비 R03AK 사용량",
    "R03DC_usage_per_patient": "J45 환자 수 대비 R03DC 사용량",
    "avg_temp": "평균기온",
    "avg_min_temp": "평균 최저기온",
    "avg_max_temp": "평균 최고기온",
    "avg_humidity": "평균 상대습도",
    "pm10": "미세먼지(PM10)",
    "pm25": "초미세먼지(PM2.5)",
    "o3": "오존(O₃)",
    "no2": "이산화질소(NO₂)",
    "medical_provider_count": "전체 의료기관 수",
    "tertiary_hospital_count": "상급종합병원 수",
    "general_hospital_count": "종합병원 수",
    "hospital_count": "병원 수",
    "psychiatric_hospital_count": "정신병원 수",
    "clinic_count": "의원 수",
    "pharmacy_count": "약국 수",
    "medical_providers_per_10000": "인구 1만 명당 의료기관 수",
    "clinics_per_10000": "인구 1만 명당 의원 수",
    "pharmacies_per_10000": "인구 1만 명당 약국 수",
    "general_hospitals_per_100000": "인구 10만 명당 종합병원 수",
    "tertiary_hospitals_per_100000": "인구 10만 명당 상급종합병원 수",
}

OPERATION_LABELS = {
    "mean": "기간 평균",
    "sum": "기간 합계",
    "min": "최솟값",
    "max": "최댓값",
    "latest": "기간 마지막 값",
}


def metric_label(metric: str) -> str:
    """Return a stable Korean label including the technical metric name."""
    return f"{METRIC_LABELS.get(metric, metric)} · {metric}"


def metric_options() -> tuple[str, ...]:
    return tuple(METRICS)


def allowed_operations(metric: str) -> tuple[str, ...]:
    if metric not in METRICS:
        return ()
    return tuple(METRICS[metric]["aggregations"])


def trend_frame(result: Mapping[str, Any]) -> pd.DataFrame:
    """Create chart-ready monthly data without recalculating tool values."""
    if result.get("status") != "ok":
        return pd.DataFrame(columns=["year_month", "value", "change_from_previous", "change_rate_pct"])
    return pd.DataFrame(result["data"]["points"])


def comparison_frames(result: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if result.get("status") != "ok":
        return pd.DataFrame(columns=["region", "value"]), pd.DataFrame(columns=["region", "year_month", "value"])
    metric = result["metric"]
    summary = pd.DataFrame(result["data"]["summary"])
    monthly = pd.DataFrame(result["data"]["monthly"]).rename(columns={metric: "value"})
    return summary, monthly


def prediction_frame(result: Mapping[str, Any]) -> pd.DataFrame:
    if result.get("status") != "ok":
        return pd.DataFrame(columns=["series", "value"])
    data = result["data"]
    return pd.DataFrame([
        {"series": "실제값", "value": data["actual"]},
        {"series": "저장 예측값", "value": data["prediction"]},
    ])


def anomaly_plot_frame(result: Mapping[str, Any]) -> pd.DataFrame:
    if result.get("status") != "ok":
        return pd.DataFrame(columns=["series", "value"])
    data = result["data"]
    return pd.DataFrame([
        {"series": "95% 하한", "value": data["interval_95"]["lower"]},
        {"series": "90% 하한", "value": data["interval_90"]["lower"]},
        {"series": "예측값", "value": data["prediction"]},
        {"series": "90% 상한", "value": data["interval_90"]["upper"]},
        {"series": "95% 상한", "value": data["interval_95"]["upper"]},
        {"series": "실제값", "value": data["actual"]},
    ])


def llm_ui_status(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return only display-safe provider metadata; never return key or URL."""
    config = ProviderConfig.from_environment(environ)
    return {
        "configured": config.configured,
        "provider": config.provider,
        "model": config.model,
        "error_code": (config.error or {}).get("code"),
        "message": (config.error or {}).get("message"),
    }


def public_source(source: Any) -> list[str]:
    """Normalize the already-relative source fields for safe display."""
    items = source if isinstance(source, list) else [source]
    return [str(item).replace("\\", "/") for item in items if item and not str(item).startswith(("/", "C:", "c:"))]
