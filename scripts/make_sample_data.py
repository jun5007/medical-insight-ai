"""데모용 가상 데이터와 평가 정답을 만든다. 표준 라이브러리만 쓴다.

지역 이름만 실제 시도명이고 모든 수치는 고정 시드의 난수와 임의 상수로 만든다.
원본 연구 데이터는 읽지 않으며, 값에서 실제 지역의 특성을 해석하면 안 된다.

    python scripts/make_sample_data.py
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = ROOT / "evaluation/llm_eval_cases.json"
SEED = 20260101
Q90, Q95 = 0.45, 0.55  # 가상 예상범위의 절반 너비
REGIONS = (
    "서울특별시", "부산광역시", "대구광역시", "인천광역시", "광주광역시", "대전광역시", "울산광역시",
    "세종특별자치시", "경기도", "강원특별자치도", "충청북도", "충청남도", "전북특별자치도", "전라남도",
    "경상북도", "경상남도", "제주특별자치도",
)
# 화면과 평가 질문이 이탈 사례를 항상 보여 주도록 고정한 잔차
PLANTED = {
    ("대전광역시", 1): 0.50, ("대전광역시", 2): 0.90,
    ("서울특별시", 9): 0.10, ("서울특별시", 10): -0.60, ("서울특별시", 11): 0.10,
}
LABELS = {
    "NORMAL": "예상범위 내", "HIGH_90": "90% 예상범위 초과", "LOW_90": "90% 예상범위 미만",
    "HIGH_95": "95% 예상범위 초과", "LOW_95": "95% 예상범위 미만",
}


def make_panel(rng: random.Random) -> list[dict]:
    rows = []
    for index, region in enumerate(REGIONS, 1):
        population = rng.randrange(500_000, 5_000_000, 1_000)
        elderly = rng.uniform(12, 24)
        use = {"R03AK": rng.uniform(3, 7), "R03DC": rng.uniform(8, 16)}
        rate = rng.uniform(8, 16)
        per_10k = {"medical_provider": rng.uniform(14, 22), "clinic": rng.uniform(5, 8), "pharmacy": rng.uniform(3, 6)}
        fixed = {"tertiary_hospital_count": index % 4, "general_hospital_count": rng.randint(3, 25),
                 "hospital_count": rng.randint(8, 90)}
        psychiatric = rng.randint(1, 20)
        for step in range(96):
            year, month = 2018 + step // 12, step % 12 + 1
            winter = math.cos(2 * math.pi * (month - 1) / 12)
            people = population + step * 100
            older = round(people * (elderly + step * 0.03) / 100)
            patients = round(people / 1000 * rate * (1 + 0.2 * winter + rng.gauss(0, 0.04)))
            row = {
                "region_id": f"S{index:02d}", "region": region, "year_month": f"{year}-{month:02d}",
                "year": year, "month": month, "patient_count": patients,
                "visit_days": round(patients * rng.uniform(1.4, 1.7)), "claim_count": round(patients * rng.uniform(1.2, 1.4)),
                "population_total": people, "population_65plus": older,
                "elderly_ratio": round(older / people * 100, 4),
                "j45_patients_per_1000": round(patients / people * 1000, 6),
            }
            row["total_cost"] = row["visit_days"] * 20_000
            row["insurer_cost"] = row["visit_days"] * 14_000
            for code, base in use.items():
                usage = round(people / 1000 * base * (1 + 0.1 * winter + step * 0.001 + rng.gauss(0, 0.05)))
                hidden = rng.randint(1, 4) if rng.random() < 0.05 else 0
                row |= {f"{code}_usage": usage, f"{code}_cost": usage * 300,
                        f"{code}_usage_per_1000": round(usage / people * 1000, 6),
                        f"{code}_usage_per_patient": round(usage / patients, 6),
                        f"{code}_detail_complete": not hidden, f"{code}_suppressed_cells": hidden}
            temperature = 13 - 13 * winter + rng.gauss(0, 1)
            # 결측과 0을 구분하는 동작을 보여 주기 위한 가상 결측
            no_weather = region == "세종특별자치시" and year == 2018
            row |= {name: "" if no_weather else round(value, 2) for name, value in {
                "avg_temp": temperature, "avg_min_temp": temperature - 5, "avg_max_temp": temperature + 5,
                "avg_humidity": 65 - 8 * winter + rng.gauss(0, 3)}.items()}
            row |= {"pm10": round(38 + 10 * winter + rng.gauss(0, 3), 2), "pm25": round(20 + 6 * winter + rng.gauss(0, 2), 2),
                    "o3": round(0.032 - 0.01 * winter + rng.gauss(0, 0.002), 5),
                    "no2": round(0.016 + 0.005 * winter + rng.gauss(0, 0.001), 5)}
            row |= {f"{name}_count": round(people / 10_000 * value) for name, value in per_10k.items()} | fixed
            row["psychiatric_hospital_count"] = "" if year <= 2020 else psychiatric
            for name, source in (("medical_providers", "medical_provider"), ("clinics", "clinic"), ("pharmacies", "pharmacy")):
                row[f"{name}_per_10000"] = round(row[f"{source}_count"] / people * 10_000, 6)
            for name in ("general_hospital", "tertiary_hospital"):
                row[f"{name}s_per_100000"] = round(row[f"{name}_count"] / people * 100_000, 6)
            rows.append(row)
    return rows


def make_predictions(panel: list[dict], rng: random.Random) -> list[dict]:
    rows, previous, run = [], None, 0
    for source in (row for row in panel if row["year"] == 2025):
        region, month, actual = source["region"], source["month"], source["R03AK_usage_per_1000"]
        noise = rng.gauss(0, 0.3)
        prediction = round(actual - PLANTED.get((region, month), noise), 6)
        residual = round(actual - prediction, 6)
        size = abs(residual)
        direction = "" if size <= Q90 else "high" if residual > 0 else "low"
        run = (run + 1 if previous == (region, direction) else 1) if direction else 0
        previous = (region, direction)
        score = round(max(0.0, size - Q95) / Q95, 6)
        level = 0 if size <= Q90 else 1 if size <= Q95 else 3 if run >= 2 or score >= 1 else 2
        status = "NORMAL" if level == 0 else f"{direction.upper()}_{90 if level == 1 else 95}"
        rows.append({
            "region_id": source["region_id"], "region": region, "target_month": source["year_month"], "actual": actual,
            "prediction": prediction, "residual": residual, "absolute_residual": size,
            "lower_90_raw": round(prediction - Q90, 6), "upper_90_raw": round(prediction + Q90, 6),
            "lower_95_raw": round(prediction - Q95, 6), "upper_95_raw": round(prediction + Q95, 6),
            "exceedance_direction_90": direction, "same_direction_run_length_90": run, "exceedance_score_95": score,
            "anomaly_level": level, "status_code": status, "status_label": LABELS[status],
        })
    return rows


def make_tables() -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    panel = make_panel(rng)
    predictions = make_predictions(panel, rng)
    coverage = [{"nominal_coverage": nominal, "empirical_coverage":
                 round(sum(row["absolute_residual"] <= limit for row in predictions) / len(predictions), 6)}
                for nominal, limit in ((0.90, Q90), (0.95, Q95))]
    return {
        "panel.csv": panel,
        "predictions_2025.csv": predictions,
        "conformal_metrics.csv": coverage,
    }


def expected_facts(tables: dict[str, list[dict]]) -> dict[str, dict]:
    """분석 도구를 거치지 않고 표에서 바로 구한 평가 정답."""
    use = {(r["region"], r["year_month"]): r["R03AK_usage_per_1000"] for r in tables["panel.csv"]}
    saved = {(r["region"], r["target_month"]): r for r in tables["predictions_2025.csv"]}
    seoul, chungnam, daejeon, busan = "서울특별시", "충청남도", "대전광역시", "부산광역시"
    panel = {(r["region"], r["year_month"]): r for r in tables["panel.csv"]}

    def series(region: str, metric: str, start: int, end: int) -> list:
        return [panel[region, f"{year}-{month:02d}"][metric] for year in range(start, end + 1) for month in range(1, 13)]

    def single(region: str, month: str, metric: str) -> dict:
        value = panel[region, month][metric]
        return {"metric": metric, "data.region": region, "data.year_month": month,
                "data.value": None if value == "" else value, "data.is_missing": value == ""}

    def compared(metric: str, start: int, end: int, pick, *regions: str) -> dict:
        facts = {"metric": metric, "row_count": len(regions) * (end - start + 1) * 12}
        for index, region in enumerate(regions):
            facts |= {f"data.summary.{index}.region": region,
                      f"data.summary.{index}.value": pick(series(region, metric, start, end))}
        return facts

    def mean(region: str) -> float:
        return sum(use[region, f"2024-{month:02d}"] for month in range(1, 13)) / 12

    def stored(region: str, month: str, **paths: str) -> dict:
        return {"data.region": region, "data.target_month": month,
                **{path.replace("__", "."): saved[region, month][column] for path, column in paths.items()}}

    interval = {"data__interval_95__lower": "lower_95_raw", "data__interval_95__upper": "upper_95_raw"}
    pair = {"data__actual": "actual", "data__prediction": "prediction"}
    first, last = use[daejeon, "2024-01"], use[daejeon, "2024-12"]
    dust = series(busan, "pm10", 2019, 2021)
    jeju_errors = [r["residual"] for r in tables["predictions_2025.csv"] if r["region"] == "제주특별자치도"]
    level = {"data__anomaly_level": "anomaly_level"}
    return {
        "Q01_SINGLE_METRIC": {"metric": "R03AK_usage_per_1000", "unit": "인구 1,000명당 HIRA totUseQty", "data.region": seoul,
                              "data.year_month": "2024-01", "data.value": use[seoul, "2024-01"]},
        "Q02_REGION_COMPARE": {"data.summary.0.region": seoul, "data.summary.0.value": mean(seoul),
                               "data.summary.1.region": chungnam, "data.summary.1.value": mean(chungnam), "row_count": 24},
        "Q03_MONTHLY_TREND": {"filters.region": "대전", "data.period.start": "2024-01", "data.period.end": "2024-12",
                              "data.first_value": first, "data.last_value": last, "data.total_change": last - first, "row_count": 12},
        "Q04_PREDICTION_DAEJEON": stored(daejeon, "2025-02", **pair, data__residual="residual")
        | {"data.residual_definition": "actual - prediction", "data.is_new_prediction": False},
        "Q05_ANOMALY_DAEJEON": stored(daejeon, "2025-02", **pair, **interval, data__anomaly_level="anomaly_level",
                                     data__interval_90__lower="lower_90_raw", data__interval_90__upper="upper_90_raw"),
        "Q06_PREDICTION_OTHER_REGION": stored(busan, "2025-07", **pair, data__residual="residual",
                                              data__absolute_error="absolute_residual"),
        "Q07_ANOMALY_OTHER_REGION": stored(seoul, "2025-10", **pair, **interval, data__anomaly_level="anomaly_level",
                                          data__direction_90="exceedance_direction_90"),
        "Q08_CONTEXT_FOLLOWUP": {"data.region": seoul, "data.year_month": "2024-02", "data.value": use[seoul, "2024-02"]},
        "Q13_SUM_THREE_REGIONS": compared("visit_days", 2023, 2023, sum, seoul, busan, "대구광역시"),
        "Q14_LATEST_STOCK": compared("elderly_ratio", 2022, 2023, lambda values: values[-1], "경기도", "강원특별자치도"),
        "Q15_MAX": compared("pm25", 2024, 2024, max, "인천광역시", "울산광역시"),
        "Q16_MIN": compared("avg_temp", 2021, 2021, min, "전라남도", "제주특별자치도"),
        "Q17_OLD_NAME_GANGWON": single("강원특별자치도", "2022-08", "patient_count"),
        "Q18_OLD_NAME_JEONBUK": single("전북특별자치도", "2019-11", "pharmacies_per_10000"),
        "Q19_MISSING_WEATHER": single("세종특별자치시", "2018-07", "avg_temp"),
        "Q20_TRUE_ZERO": single("경상남도", "2024-06", "tertiary_hospital_count"),
        "Q21_MULTI_YEAR_TREND": {"metric": "pm10", "row_count": 36, "data.first_value": dust[0], "data.last_value": dust[-1],
                                 "data.total_change": dust[-1] - dust[0]},
        "Q22_TREND_STARTS_MISSING": {"metric": "avg_temp", "row_count": 24, "data.first_value": None, "data.total_change": None,
                                     "data.last_value": panel["세종특별자치시", "2019-12"]["avg_temp"]},
        "Q23_ERROR_WITH_REGION_METRICS": stored("제주특별자치도", "2025-12", **pair, data__residual="residual")
        | {"data.region_2025_metrics.n": 12,
           "data.region_2025_metrics.RMSE": math.sqrt(sum(e * e for e in jeju_errors) / 12),
           "data.region_2025_metrics.MAE": sum(map(abs, jeju_errors)) / 12},
        "Q24_ANOMALY_LEVEL1": stored(daejeon, "2025-01", **pair, **interval, **level, data__direction_90="exceedance_direction_90"),
        "Q25_ANOMALY_NORMAL": stored("제주특별자치도", "2025-05", **pair, **interval, **level) | {"data.is_anomaly_candidate": False},
        "Q26_CONTEXT_SWITCH_REGION": stored(busan, "2025-02", **pair, **interval, **level),
    }


def render() -> dict[Path, str]:
    """쓸 파일의 경로와 내용. 테스트가 커밋된 파일과 비교한다."""
    tables = make_tables()
    files = {}
    for name, rows in tables.items():
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[ROOT / "sample_data" / name] = text.getvalue()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    facts = expected_facts(tables)
    for case in cases["cases"]:
        case["expected_facts"] = facts.get(case["id"], {})
    files[CASES_PATH] = json.dumps(cases, ensure_ascii=False, indent=2) + "\n"
    return files


if __name__ == "__main__":
    for path, text in render().items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT).as_posix(), f"{len(text.encode()):,} bytes")
