"""JSON-serializable, read-only tools over the bundled synthetic CSV files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
import math

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = PROJECT_ROOT / "sample_data/panel.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "sample_data/predictions_2025.csv"
CONFORMAL_PATH = PROJECT_ROOT / "sample_data/conformal_metrics.csv"

SAMPLE_WARNING = "모든 수치는 데모용 가상 데이터이며 실제 지역의 의료이용이나 의약품 사용량이 아닙니다."
J45_WARNING = "J45는 환자 거주지 유병률이 아니라 요양기관 소재지 기준 의료이용 자료입니다."
LINKAGE_WARNING = "J45 환자와 R03AK/R03DC 사용량은 개인 단위로 연결되어 있지 않습니다."
DRUG_WARNING = (
    "HIRA totUseQty의 제품별 세부 단위 동질성이 보장되지 않으므로 원시 사용량을 처방 건수나 "
    "복용량으로 해석하거나 R03AK와 R03DC 사이에서 직접 비교하지 않습니다."
)
CAUSAL_WARNING = "기상·대기오염과 의약품 사용량의 동시 변화는 인과관계를 입증하지 않습니다."
RESOURCE_WARNING = "의료자원 월 값은 분기 원자료 값을 해당 분기의 세 달에 반복 연결한 값일 수 있습니다."
ANOMALY_WARNING = (
    "이상후보는 의료 위험지역이나 질병 확산지역 판정이 아니라 저장된 예측의 예상범위를 "
    "벗어난 후속 검토 대상입니다."
)


def _m(unit: str, source: str, *aggregations: str) -> dict[str, Any]:
    return {"unit": unit, "source": source, "aggregations": aggregations}


# Period sum is enabled only for monthly flows. Ratios, stocks, environmental
# means, and repeated quarterly resources intentionally reject sum.
METRICS: dict[str, dict[str, Any]] = {
    "patient_count": _m("명", "HIRA J45", "mean", "min", "max"),
    "visit_days": _m("일", "HIRA J45", "sum", "mean", "min", "max"),
    "claim_count": _m("건", "HIRA J45", "sum", "mean", "min", "max"),
    "total_cost": _m("HIRA 공개 비용 단위", "HIRA J45", "sum", "mean"),
    "insurer_cost": _m("HIRA 공개 비용 단위", "HIRA J45", "sum", "mean"),
    "j45_patients_per_1000": _m("인구 1,000명당 명", "HIRA J45 + KOSIS", "mean", "min", "max"),
    "population_total": _m("명", "KOSIS 주민등록인구", "mean", "min", "max", "latest"),
    "population_65plus": _m("명", "KOSIS 주민등록인구", "mean", "min", "max", "latest"),
    "elderly_ratio": _m("%", "KOSIS 주민등록인구", "mean", "min", "max", "latest"),
    "R03AK_usage": _m("HIRA 공개 totUseQty", "HIRA 의약품사용정보", "sum", "mean", "min", "max"),
    "R03DC_usage": _m("HIRA 공개 totUseQty", "HIRA 의약품사용정보", "sum", "mean", "min", "max"),
    "R03AK_cost": _m("HIRA 공개 비용 단위", "HIRA 의약품사용정보", "sum", "mean"),
    "R03DC_cost": _m("HIRA 공개 비용 단위", "HIRA 의약품사용정보", "sum", "mean"),
    "R03AK_usage_per_1000": _m("인구 1,000명당 HIRA totUseQty", "HIRA + KOSIS", "mean", "min", "max"),
    "R03DC_usage_per_1000": _m("인구 1,000명당 HIRA totUseQty", "HIRA + KOSIS", "mean", "min", "max"),
    "R03AK_usage_per_patient": _m("J45 환자수 대비 HIRA totUseQty", "HIRA 집계자료", "mean", "min", "max"),
    "R03DC_usage_per_patient": _m("J45 환자수 대비 HIRA totUseQty", "HIRA 집계자료", "mean", "min", "max"),
    "avg_temp": _m("°C", "KMA ASOS", "mean", "min", "max"),
    "avg_min_temp": _m("°C", "KMA ASOS", "mean", "min", "max"),
    "avg_max_temp": _m("°C", "KMA ASOS", "mean", "min", "max"),
    "avg_humidity": _m("%", "KMA ASOS", "mean", "min", "max"),
    "pm10": _m("µg/m³", "AirKorea", "mean", "min", "max"),
    "pm25": _m("µg/m³", "AirKorea", "mean", "min", "max"),
    "o3": _m("ppm", "AirKorea", "mean", "min", "max"),
    "no2": _m("ppm", "AirKorea", "mean", "min", "max"),
    "medical_provider_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "tertiary_hospital_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "general_hospital_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "hospital_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "psychiatric_hospital_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "clinic_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "pharmacy_count": _m("개소", "KOSIS DT_MIRE01", "mean", "min", "max", "latest"),
    "medical_providers_per_10000": _m("인구 10,000명당 개소", "KOSIS", "mean", "min", "max", "latest"),
    "clinics_per_10000": _m("인구 10,000명당 개소", "KOSIS", "mean", "min", "max", "latest"),
    "pharmacies_per_10000": _m("인구 10,000명당 개소", "KOSIS", "mean", "min", "max", "latest"),
    "general_hospitals_per_100000": _m("인구 100,000명당 개소", "KOSIS", "mean", "min", "max", "latest"),
    "tertiary_hospitals_per_100000": _m("인구 100,000명당 개소", "KOSIS", "mean", "min", "max", "latest"),
}

REGION_ALIASES = {
    "서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시",
    "광주": "광주광역시", "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시",
    "경기": "경기도", "강원": "강원특별자치도", "강원도": "강원특별자치도", "충북": "충청북도",
    "충남": "충청남도", "전북": "전북특별자치도", "전라북도": "전북특별자치도", "전남": "전라남도",
    "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도",
}


def _base(tool: str, filters: dict[str, Any], metric: Any = None) -> dict[str, Any]:
    return {"tool_name": tool, "status": "ok", "filters": filters, "metric": metric,
            "unit": METRICS.get(metric, {}).get("unit") if isinstance(metric, str) else None,
            "data": None, "source_file": None, "row_count": 0, "warnings": [], "error": None}


def _error(result: dict[str, Any], code: str, message: str) -> dict[str, Any]:
    result.update(status="error", error={"code": code, "message": message})
    return result


@lru_cache(maxsize=None)
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"region_id": str})


def _json(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _records(frame: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    return [{column: _json(row[column]) for column in columns} for _, row in frame.iterrows()]


def _region(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, "region은 비어 있지 않은 문자열이어야 합니다."
    candidate = REGION_ALIASES.get(value.strip(), value.strip())
    if candidate not in set(_read(PANEL_PATH)["region"].unique()):
        return None, f"존재하지 않는 지역입니다: {value}"
    return candidate, None


def _metric(value: Any) -> tuple[str | None, str | None]:
    requested = list(value) if isinstance(value, (list, tuple, set)) else [value]
    if {"R03AK_usage", "R03DC_usage"}.issubset({str(item) for item in requested}):
        return None, "R03AK와 R03DC 원시 totUseQty의 직접 비교는 허용되지 않습니다."
    if len(requested) != 1 or not isinstance(requested[0], str):
        return None, "metric은 지원되는 단일 지표명이어야 합니다."
    if requested[0] not in METRICS:
        return None, f"지원하지 않는 지표입니다: {requested[0]}"
    return requested[0], None


def _period(year: Any, month: Any, prediction: bool = False) -> str | None:
    if isinstance(year, bool) or not isinstance(year, int) or isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
        return "year는 정수, month는 1~12의 정수여야 합니다."
    if prediction and year != 2025:
        return "저장된 2025 결과만 조회할 수 있으며 신규 예측은 생성하지 않습니다."
    if not prediction and not 2018 <= year <= 2025:
        return "패널 데이터의 지원 연도는 2018~2025입니다."
    return None


def _warnings(metric: str, row: pd.Series | None = None) -> list[str]:
    result = [SAMPLE_WARNING]
    if metric.startswith("j45") or metric in {"patient_count", "visit_days", "claim_count", "total_cost", "insurer_cost"}:
        result.append(J45_WARNING)
    if metric.startswith("R03"):
        result.extend([DRUG_WARNING, LINKAGE_WARNING])
        if row is not None:
            code = metric[:5]
            complete, suppressed = bool(row[f"{code}_detail_complete"]), int(row[f"{code}_suppressed_cells"])
            if not complete:
                result.append(f"{code} 하위 세부 셀 {suppressed}개가 억제/미제공되어 detail_complete=False이며 0으로 대체하지 않았습니다.")
    if metric in {"avg_temp", "avg_min_temp", "avg_max_temp", "avg_humidity", "pm10", "pm25", "o3", "no2"}:
        result.append(CAUSAL_WARNING)
    if any(token in metric for token in ("hospital", "clinic", "pharmac", "medical_provider")):
        result.append(RESOURCE_WARNING)
    if metric == "psychiatric_hospital_count":
        result.append("2018~2020 정신병원 분류 결측은 실제 0이 아니라 구조적 미제공입니다.")
    return result


def query_metric(region: str, year: int, month: int, metric: str) -> dict[str, Any]:
    result = _base("query_metric", {"region": region, "year": year, "month": month}, metric)
    canonical, problem = _region(region)
    if problem:
        return _error(result, "INVALID_REGION", problem)
    if problem := _period(year, month):
        return _error(result, "INVALID_PERIOD", problem)
    name, problem = _metric(metric)
    if problem:
        return _error(result, "INVALID_METRIC", problem)
    selected = _read(PANEL_PATH).query("region == @canonical and year == @year and month == @month")
    if len(selected) != 1:
        return _error(result, "ROW_COUNT_MISMATCH", f"고유한 지역-월 1행을 예상했으나 {len(selected)}행입니다.")
    row = selected.iloc[0]
    quality = None
    if name.startswith("R03"):
        code = name[:5]
        quality = {"detail_complete": bool(row[f"{code}_detail_complete"]),
                   "suppressed_cells": int(row[f"{code}_suppressed_cells"]),
                   "suppressed_cells_replaced_with_zero": False}
    elif name == "psychiatric_hospital_count":
        quality = {"structural_missing_distinct_from_zero": True}
    result.update(metric=name, unit=METRICS[name]["unit"], data={"region": canonical, "region_id": row["region_id"],
                  "year_month": row["year_month"], "value": _json(row[name]), "is_observed": True,
                  "is_missing": bool(pd.isna(row[name])), "data_quality": quality},
                  source_file=str(PANEL_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), row_count=1,
                  warnings=_warnings(name, row))
    return result


def _aggregate(series: pd.Series, operation: str) -> Any:
    if operation == "latest":
        values = series.dropna()
        return _json(values.iloc[-1]) if len(values) else None
    return _json(getattr(series, operation)(skipna=True))


def compare_regions(regions: list[str], start_year: int, end_year: int, metric: str, operation: str = "mean") -> dict[str, Any]:
    result = _base("compare_regions", {"regions": regions, "start_year": start_year, "end_year": end_year, "operation": operation}, metric)
    if not isinstance(regions, list) or len(regions) < 2:
        return _error(result, "INVALID_REGIONS", "regions는 두 개 이상의 지역 목록이어야 합니다.")
    canonical: list[str] = []
    for item in regions:
        region, problem = _region(item)
        if problem:
            return _error(result, "INVALID_REGION", problem)
        if region not in canonical:
            canonical.append(region)
    if len(canonical) < 2:
        return _error(result, "INVALID_REGIONS", "중복 제거 후 두 개 이상의 지역이 필요합니다.")
    if not isinstance(start_year, int) or not isinstance(end_year, int) or start_year > end_year or start_year < 2018 or end_year > 2025:
        return _error(result, "INVALID_PERIOD", "기간은 2018~2025 안에서 올바른 순서로 지정해야 합니다.")
    name, problem = _metric(metric)
    if problem:
        return _error(result, "INVALID_METRIC", problem)
    if operation not in METRICS[name]["aggregations"]:
        allowed = ", ".join(METRICS[name]["aggregations"])
        return _error(result, "AGGREGATION_NOT_ALLOWED", f"{name}에는 {operation} 집계를 허용하지 않습니다. 허용값: {allowed}")
    frame = _read(PANEL_PATH)
    selected = frame[frame["region"].isin(canonical) & frame["year"].between(start_year, end_year)].copy()
    expected = len(canonical) * (end_year - start_year + 1) * 12
    if len(selected) != expected:
        return _error(result, "ROW_COUNT_MISMATCH", f"{expected}행을 예상했으나 {len(selected)}행입니다.")
    summaries = [{"region": region, "operation": operation, "value": _aggregate(group[name], operation),
                  "observations": int(group[name].notna().sum())}
                 for region, group in selected.sort_values("year_month", kind="stable").groupby("region", sort=False)]
    result.update(metric=name, unit=METRICS[name]["unit"], data={"summary": summaries,
                  "monthly": _records(selected.sort_values(["region", "year_month"]), ["region", "year_month", name])},
                  source_file=str(PANEL_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), row_count=len(selected),
                  warnings=_warnings(name))
    return result


def trend_analysis(region: str, metric: str, start_year: int = 2018, end_year: int = 2025) -> dict[str, Any]:
    result = _base("trend_analysis", {"region": region, "start_year": start_year, "end_year": end_year}, metric)
    canonical, problem = _region(region)
    if problem:
        return _error(result, "INVALID_REGION", problem)
    name, problem = _metric(metric)
    if problem:
        return _error(result, "INVALID_METRIC", problem)
    if not isinstance(start_year, int) or not isinstance(end_year, int) or start_year > end_year or start_year < 2018 or end_year > 2025:
        return _error(result, "INVALID_PERIOD", "기간은 2018~2025 안에서 올바른 순서로 지정해야 합니다.")
    selected = _read(PANEL_PATH).query("region == @canonical and year >= @start_year and year <= @end_year").sort_values("year_month")
    if len(selected) != (end_year - start_year + 1) * 12:
        return _error(result, "ROW_COUNT_MISMATCH", "선택한 기간의 월별 행이 완전하지 않습니다.")
    values = pd.to_numeric(selected[name], errors="coerce")
    previous, change = values.shift(1), values - values.shift(1)
    rate = change.div(previous).mul(100).where(previous.notna() & previous.ne(0) & values.notna())
    points = [{"year_month": row["year_month"], "value": _json(values.iloc[pos]),
               "change_from_previous": _json(change.iloc[pos]), "change_rate_pct": _json(rate.iloc[pos])}
              for pos, (_, row) in enumerate(selected.iterrows())]
    total_change = _json(values.iloc[-1] - values.iloc[0]) if pd.notna(values.iloc[0]) and pd.notna(values.iloc[-1]) else None
    result.update(metric=name, unit=METRICS[name]["unit"], data={"period": {"start": f"{start_year}-01", "end": f"{end_year}-12"},
                  "points": points, "first_value": _json(values.iloc[0]), "last_value": _json(values.iloc[-1]), "total_change": total_change},
                  source_file=str(PANEL_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), row_count=len(selected), warnings=_warnings(name))
    return result


def prediction_error(region: str, year: int, month: int, include_region_metrics: bool = True) -> dict[str, Any]:
    result = _base("prediction_error", {"region": region, "year": year, "month": month}, "R03AK_usage_per_1000")
    canonical, problem = _region(region)
    if problem:
        return _error(result, "INVALID_REGION", problem)
    if problem := _period(year, month, prediction=True):
        return _error(result, "INVALID_PERIOD", problem)
    target = f"{year:04d}-{month:02d}"
    frame = _read(PREDICTIONS_PATH)
    selected = frame.query("region == @canonical and target_month == @target")
    if len(selected) != 1:
        return _error(result, "ROW_COUNT_MISMATCH", f"고유한 저장 예측 1행을 예상했으나 {len(selected)}행입니다.")
    row = selected.iloc[0]
    data = {"region": canonical, "region_id": row["region_id"], "target_month": row["target_month"],
            "actual": float(row["actual"]), "prediction": float(row["prediction"]), "residual": float(row["residual"]),
            "absolute_error": float(row["absolute_residual"]), "residual_definition": "actual - prediction",
            "prediction_kind": "stored_2025_out_of_time_result", "is_new_prediction": False,
            "evaluation_period": "2025-01~2025-12"}
    if include_region_metrics:
        group = frame.query("region == @canonical")
        data["region_2025_metrics"] = {"n": len(group), "RMSE": float(group["residual"].pow(2).mean() ** 0.5),
                                       "MAE": float(group["absolute_residual"].mean()),
                                       "bias_actual_minus_prediction": float(group["residual"].mean())}
    result.update(unit=METRICS["R03AK_usage_per_1000"]["unit"], data=data,
                  source_file=str(PREDICTIONS_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"), row_count=1,
                  warnings=[SAMPLE_WARNING, DRUG_WARNING, "2026년 이후의 관측값이나 신규 예측을 생성하지 않습니다."])
    return result


def anomaly_lookup(region: str, year: int, month: int) -> dict[str, Any]:
    result = _base("anomaly_lookup", {"region": region, "year": year, "month": month}, "R03AK_usage_per_1000")
    canonical, problem = _region(region)
    if problem:
        return _error(result, "INVALID_REGION", problem)
    if problem := _period(year, month, prediction=True):
        return _error(result, "INVALID_PERIOD", problem)
    target = f"{year:04d}-{month:02d}"
    selected = _read(PREDICTIONS_PATH).query("region == @canonical and target_month == @target")
    if len(selected) != 1:
        return _error(result, "ROW_COUNT_MISMATCH", f"고유한 저장 예측 1행을 예상했으나 {len(selected)}행입니다.")
    row = selected.iloc[0]
    level = int(row["anomaly_level"])
    coverage_frame = _read(CONFORMAL_PATH)
    coverage = {str(int(round(float(item.nominal_coverage) * 100))): float(item.empirical_coverage)
                for item in coverage_frame.itertuples()}
    definitions = {"0": "90% 예상범위 내부", "1": "90% 예상범위 밖이지만 95% 예상범위 내부", "2": "95% 예상범위 밖",
                   "3": "95% 예상범위 밖이며 같은 방향 90% 이탈이 2개월 이상이거나 exceedance_score_95가 1 이상"}
    data = {"region": canonical, "region_id": row["region_id"], "target_month": row["target_month"],
            "anomaly_level": level, "level_definition": definitions[str(level)], "actual": float(row["actual"]),
            "prediction": float(row["prediction"]), "residual_actual_minus_prediction": float(row["residual"]),
            "interval_90": {"lower": float(row["lower_90_raw"]), "upper": float(row["upper_90_raw"])},
            "interval_95": {"lower": float(row["lower_95_raw"]), "upper": float(row["upper_95_raw"])},
            "direction_90": _json(row["exceedance_direction_90"]),
            "same_direction_run_length_90": int(row["same_direction_run_length_90"]),
            "exceedance_score_95": float(row["exceedance_score_95"]),
            "monitoring_status": {"code": row["status_code"], "label": row["status_label"]},
            "is_anomaly_candidate": level > 0, "level_definitions": definitions,
            "empirical_coverage_2025": coverage}
    result.update(unit=METRICS["R03AK_usage_per_1000"]["unit"], data=data,
                  source_file=[str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
                               for path in (PREDICTIONS_PATH, CONFORMAL_PATH)], row_count=1,
                  warnings=[SAMPLE_WARNING, ANOMALY_WARNING,
                            f"2025년에 실제값이 예상범위 안에 든 비율은 명목 90% 구간 {coverage['90']:.2%}, 명목 95% 구간 {coverage['95']:.2%}입니다."])
    return result
