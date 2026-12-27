"""Streamlit UI for Medical Insight AI.

Importing this module performs no API request.  The LLM agent is invoked only
after a configured user explicitly acknowledges possible usage charges and
submits a question from the AI page.
"""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .agent import MedicalInsightAgent
from .tools import SAMPLE_WARNING, anomaly_lookup, compare_regions, prediction_error, query_metric, trend_analysis
from .web_helpers import (
    METRIC_LABELS,
    MONTHS,
    OPERATION_LABELS,
    REGIONS,
    YEARS,
    allowed_operations,
    anomaly_plot_frame,
    comparison_frames,
    llm_ui_status,
    metric_label,
    metric_options,
    prediction_frame,
    public_source,
    trend_frame,
)


PAGE_TITLE = "Medical Insight AI"
SUBTITLE = "지역별 천식 의료이용 데이터 조회와 수치 검증형 LLM 데모"
PAGES = ("홈", "데이터 탐색", "예측 분석", "이상후보 분석", "AI 분석 챗봇")


def _css() -> None:
    st.markdown(
        """
        <style>
        :root { --navy:#0b2136; --teal:#0d9488; --mist:#f3f7f7; --ink:#183142; }
        .stApp { word-break: keep-all; background: linear-gradient(180deg, #f8fbfb 0%, #ffffff 42%); color: var(--ink); }
        [data-testid="stSidebar"] { background: #0b2136; }
        [data-testid="stSidebar"] * { color: #eef8f7 !important; }
        [data-testid="stSidebar"] div[role="radiogroup"] label { padding:.35rem .5rem; border-radius:.6rem; }
        [data-testid="stMetric"] { background:#fff; border:1px solid #d9e7e5; border-radius:14px; padding:1rem; box-shadow:0 6px 20px rgba(11,33,54,.05); }
        .hero { padding:2.1rem 2.2rem; border-radius:22px; background:linear-gradient(125deg,#0b2136,#0f766e); color:white; margin:.4rem 0 1.5rem; box-shadow:0 16px 35px rgba(11,33,54,.18); }
        .hero h1 { margin:0; font-size:2.45rem; letter-spacing:-.04em; }
        .hero p { margin:.7rem 0 0; color:#d9f3ef; font-size:1.05rem; }
        .eyebrow { font-size:.77rem; letter-spacing:.13em; font-weight:800; color:#77d7cb; margin-bottom:.55rem; }
        .soft-card { background:#fff; border:1px solid #dbe8e7; border-radius:16px; padding:1.15rem 1.2rem; min-height:145px; box-shadow:0 6px 20px rgba(11,33,54,.04); }
        .soft-card h4 { margin:0 0 .55rem; color:#0f766e; }
        .level-pill { display:inline-block; padding:.35rem .7rem; border-radius:999px; background:#0b2136; color:white; font-weight:800; }
        .caption { color:#527080; font-size:.88rem; }
        div[data-testid="stAlert"] { border-radius:14px; }
        .block-container { max-width:1240px; padding-top:2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
    st.warning(SAMPLE_WARNING)


def _error(result: dict[str, Any]) -> None:
    error = result.get("error") or {}
    st.error(error.get("message", "요청한 결과를 확인할 수 없습니다."))


def _evidence(result: dict[str, Any]) -> None:
    with st.expander("출처 · 조회 조건 · 계산 세부사항"):
        st.write("출처")
        for source in public_source(result.get("source_file")):
            st.code(source, language=None)
        st.write("필터", result.get("filters") or {})
        st.write(f"조회 행 수: {result.get('row_count', 0):,}")
    warnings = result.get("warnings") or []
    if warnings:
        with st.expander("해석 및 데이터 품질 주의사항", expanded=True):
            for warning in warnings:
                st.warning(warning)


def _home() -> None:
    _hero("EVIDENCE-FIRST HEALTH DATA", PAGE_TITLE, SUBTITLE)
    st.markdown("### 계산은 도구가, 설명은 LLM이")
    st.write(
        "2018년 1월부터 2025년 12월까지 17개 시도의 가상 월별 자료와, "
        "저장된 2025년 가상 예측·예상범위 이탈 결과를 조회합니다. LLM이 없어도 데이터 탐색 기능은 동작합니다."
    )
    cols = st.columns(3)
    cards = [
        ("데이터 탐색", "지역·기간·지표를 직접 선택해 값, 월별 추세, 지역 비교를 확인합니다."),
        ("2025 저장 결과", "저장된 예측과 예상범위 이탈 후보를 조회하며 신규 예측은 만들지 않습니다."),
        ("검증형 AI 연결", "설정된 LLM이 도구를 호출하면 구조화 수치와 근거를 결정론적으로 대조합니다."),
    ]
    for column, (title, body) in zip(cols, cards):
        column.markdown(f'<div class="soft-card"><h4>{title}</h4><div>{body}</div></div>', unsafe_allow_html=True)
    st.markdown("### 데이터 범위와 해석 경계")
    left, right = st.columns(2)
    with left:
        st.info("지원 범위: 17개 시도 · 2018-01~2025-12 · 1,632개 지역-월 가상 자료")
        st.info("예측/이상후보: 저장된 2025년 결과만 제공 · 2026년 이후 값 생성 없음")
    with right:
        st.warning("J45는 요양기관 소재지 기준 의료이용 자료이며 주민 유병률이 아닙니다.")
        st.warning("이상후보는 임상적 위험 또는 질병 확산 판정이 아니라 모델 예상범위 이탈 검토 대상입니다.")


def _data_explorer() -> None:
    _hero("DATA EXPLORER", "데이터 탐색", "LLM 없이도 값을 조회하고 추세와 지역 차이를 비교합니다.")
    c1, c2, c3, c4 = st.columns([1.2, .8, .8, 2.2])
    region = c1.selectbox("지역", REGIONS, index=REGIONS.index("서울특별시"), key="explore_region")
    year = c2.selectbox("연도", YEARS, index=YEARS.index(2024), key="explore_year")
    month = c3.selectbox("월", MONTHS, key="explore_month")
    metric = c4.selectbox("지표", metric_options(), index=metric_options().index("R03AK_usage_per_1000"), format_func=metric_label, key="explore_metric")

    result = query_metric(region, year, month, metric)
    if result["status"] != "ok":
        _error(result)
        return
    data = result["data"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(METRIC_LABELS.get(metric, metric), "결측" if data["value"] is None else f"{data['value']:,.3f}")
    m2.metric("단위", result["unit"])
    m3.metric("기준 기간", data["year_month"])
    m4.metric("관측 행", f"{result['row_count']}행")
    if data["is_missing"]:
        st.warning("선택한 행은 존재하지만 지표값은 결측입니다. 결측을 0으로 표시하지 않았습니다.")
    quality = data.get("data_quality") or {}
    if quality:
        st.caption("데이터 품질: " + " · ".join(f"{key}={value}" for key, value in quality.items()))

    st.markdown("### 월별 추세")
    y1, y2 = st.columns(2)
    start_year = y1.selectbox("추세 시작 연도", YEARS, index=YEARS.index(max(2018, year - 2)), key="trend_start")
    valid_ends = tuple(item for item in YEARS if item >= start_year)
    end_year = y2.selectbox("추세 종료 연도", valid_ends, index=valid_ends.index(max(year, start_year)), key="trend_end")
    trend = trend_analysis(region, metric, start_year, end_year)
    frame = trend_frame(trend)
    if not frame.empty:
        fig = px.line(frame, x="year_month", y="value", markers=True, labels={"year_month": "월", "value": result["unit"]})
        fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified", height=390)
        fig.update_traces(line_color="#0d9488", marker_color="#0b2136")
        st.plotly_chart(fig, width="stretch", key="trend_chart")
    else:
        _error(trend)

    st.markdown("### 지역 간 비교")
    default_regions = [region, "충청남도" if region != "충청남도" else "서울특별시"]
    regions = st.multiselect("비교 지역(2개 이상)", REGIONS, default=default_regions, key="compare_regions")
    operations = allowed_operations(metric)
    operation = st.selectbox("집계 방식", operations, format_func=lambda value: OPERATION_LABELS[value], key="compare_operation")
    st.caption("지표 특성에 허용된 집계만 선택할 수 있습니다. 비율·평균·재고성 지표에는 기간 합계를 제공하지 않습니다.")
    if len(regions) < 2:
        st.info("지역을 두 곳 이상 선택하면 비교 결과를 표시합니다.")
    else:
        compared = compare_regions(regions, start_year, end_year, metric, operation)
        summary, monthly = comparison_frames(compared)
        if compared["status"] == "ok":
            left, right = st.columns([.85, 1.4])
            with left:
                fig_summary = px.bar(summary, x="region", y="value", color="region", labels={"region": "지역", "value": result["unit"]})
                fig_summary.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=360)
                st.plotly_chart(fig_summary, width="stretch", key="compare_summary_chart")
            with right:
                fig_monthly = px.line(monthly, x="year_month", y="value", color="region", labels={"year_month": "월", "value": result["unit"], "region": "지역"})
                fig_monthly.update_layout(margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified", height=360)
                st.plotly_chart(fig_monthly, width="stretch", key="compare_monthly_chart")
            _evidence(compared)
        else:
            _error(compared)
    _evidence(result)


def _prediction() -> None:
    _hero("STORED 2025 RESULTS", "예측 분석", "저장된 2025년 예측 결과를 조회합니다. 이 화면은 신규 예측을 수행하지 않습니다.")
    st.info("평가 가능 기간은 2025-01~2025-12입니다. 잔차는 실제값 − 예측값으로 정의합니다.")
    c1, c2 = st.columns(2)
    region = c1.selectbox("지역", REGIONS, index=REGIONS.index("대전광역시"), key="prediction_region")
    month = c2.selectbox("목표 월", MONTHS, index=1, key="prediction_month")
    result = prediction_error(region, 2025, month)
    if result["status"] != "ok":
        _error(result)
        return
    data = result["data"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("실제값", f"{data['actual']:,.3f}")
    c2.metric("저장 예측값", f"{data['prediction']:,.3f}")
    c3.metric("잔차(실제−예측)", f"{data['residual']:+,.3f}")
    c4.metric("절대오차", f"{data['absolute_error']:,.3f}")
    frame = prediction_frame(result)
    fig = px.bar(frame, x="series", y="value", color="series", color_discrete_map={"실제값": "#0d9488", "저장 예측값": "#0b2136"}, labels={"series": "구분", "value": result["unit"]})
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=390)
    st.plotly_chart(fig, width="stretch", key="prediction_chart")
    metrics = data.get("region_2025_metrics") or {}
    if metrics:
        st.caption(f"{data['region']} 2025 평가: n={metrics['n']} · RMSE {metrics['RMSE']:.3f} · MAE {metrics['MAE']:.3f} · 편향 {metrics['bias_actual_minus_prediction']:+.3f}")
    _evidence(result)


def _anomaly() -> None:
    _hero("EXPECTED-RANGE MONITORING", "이상후보 분석", "저장된 예상범위를 벗어난 값을 확인합니다. 의료 위험 판정이 아닙니다.")
    c1, c2 = st.columns(2)
    region = c1.selectbox("지역", REGIONS, index=REGIONS.index("대전광역시"), key="anomaly_region")
    month = c2.selectbox("대상 월", MONTHS, index=1, key="anomaly_month")
    result = anomaly_lookup(region, 2025, month)
    if result["status"] != "ok":
        _error(result)
        return
    data = result["data"]
    st.markdown(f'<span class="level-pill">Level {data["anomaly_level"]}</span> &nbsp; {data["level_definition"]}', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("실제값", f"{data['actual']:,.3f}")
    c2.metric("예측값", f"{data['prediction']:,.3f}")
    c3.metric("방향(90% 범위)", data["direction_90"] or "범위 안")
    fig = go.Figure()
    fig.add_vrect(x0=data["interval_95"]["lower"], x1=data["interval_95"]["upper"], fillcolor="#dbeafe", opacity=.55, line_width=0, layer="below", annotation_text="95% 예상범위")
    fig.add_vrect(x0=data["interval_90"]["lower"], x1=data["interval_90"]["upper"], fillcolor="#99f6e4", opacity=.7, line_width=0, layer="below", annotation_text="90% 예상범위", annotation_position="bottom right")
    fig.add_trace(go.Scatter(x=[data["prediction"], data["actual"]], y=["저장 예측", "실제 관측"], mode="markers+text", text=[f"{data['prediction']:.3f}", f"{data['actual']:.3f}"], textposition="top center", marker=dict(size=17, color=["#0b2136", "#e8590c"])))
    fig.update_layout(xaxis_title=result["unit"], yaxis_title=None, showlegend=False, margin=dict(l=10, r=10, t=45, b=10), height=330)
    st.plotly_chart(fig, width="stretch", key="anomaly_chart")
    with st.expander("Level 0~3 판정 기준", expanded=True):
        for level, definition in data["level_definitions"].items():
            st.write(f"**Level {level}** — {definition}")
    _evidence(result)


def _chat() -> None:
    _hero("OPTIONAL LLM MODE", "AI 분석 챗봇", "실제 LLM이 설정된 경우에만 자연어 질문으로 검증형 분석 도구를 호출합니다.")
    status = llm_ui_status()
    if not status["configured"]:
        st.error("LLM 연결 필요")
        st.write("현재는 데이터 탐색 모드만 사용할 수 있습니다. 모의 응답을 실제 AI 분석으로 표시하지 않습니다.")
        st.caption("설정 필요: LLM_PROVIDER · LLM_MODEL · LLM_API_KEY (호환 제공자는 LLM_BASE_URL도 필요)")
    else:
        st.success(f"LLM 설정 감지: {status['provider']} · {status['model']}")
        st.warning("질문 전송 시 외부 API 호출과 사용량 과금이 발생할 수 있습니다. 앱을 여는 것만으로는 요청을 보내지 않습니다.")
    with st.expander("예시 질문"):
        st.write("• 2024년 서울과 충남의 인구 1,000명당 R03AK 사용량을 비교해 줘.")
        st.write("• 2025년 2월 대전의 예측값과 실제값을 알려줘.")
        st.write("• 2025년 2월 대전의 이상후보 Level과 예상범위를 알려줘.")

    consent = st.checkbox("외부 LLM API 호출 및 사용량 발생 가능성을 이해했으며, 질문을 전송합니다.", disabled=not status["configured"])
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("지역·기간·지표를 포함해 질문해 주세요.", disabled=not (status["configured"] and consent))
    if not question:
        return
    st.session_state.chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    if "medical_agent" not in st.session_state:
        st.session_state.medical_agent = MedicalInsightAgent.from_environment()
    with st.chat_message("assistant"):
        with st.spinner("가상 데이터를 조회하고 구조화 수치를 검증하는 중입니다..."):
            result = st.session_state.medical_agent.run(question)
        st.markdown(result["answer"])
        if result.get("validation", {}).get("status") == "passed":
            st.success("구조화 claim 검증 통과")
            st.warning("검증 범위는 구조화 claims의 지역·기간·지표·단위·수치 연결입니다. 자연어 자유서술 전체는 검증 완료가 아닙니다.")
        else:
            st.warning("구조화 수치 검증이 통과하지 않았습니다. 자유서술 전체는 검증 완료로 간주하지 않습니다.")
        with st.expander("사용 도구 · 계산 결과 · 근거"):
            st.write("사용 도구", result.get("selected_tools") or [])
            st.write("필터", result.get("filters") or [])
            st.write("근거 파일", [source for source in result.get("sources", []) if not str(source).startswith(("/", "C:", "c:"))])
            st.json(result.get("verified_data") or [])
            st.write("검증", result.get("validation") or {})
            runtime = result.get("runtime") or {}
            st.write("호출 메타데이터", {
                "provider": runtime.get("provider"),
                "model": runtime.get("model"),
                "request_count": runtime.get("request_count"),
                "latency_ms": runtime.get("latency_ms"),
                "usage": runtime.get("usage"),
                "estimated_cost_usd": runtime.get("estimated_cost_usd"),
                "cost_is_estimate": runtime.get("cost_is_estimate", True),
            })
        for warning in result.get("warnings") or []:
            st.warning(warning)
    st.session_state.chat_messages.append({"role": "assistant", "content": result["answer"]})


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon="🫁", layout="wide", initial_sidebar_state="expanded")
    _css()
    with st.sidebar:
        st.markdown("## Medical Insight AI")
        st.caption("근거 검증형 의료 데이터 분석")
        page = st.radio("화면 이동", PAGES, label_visibility="collapsed")
        st.divider()
        status = llm_ui_status()
        st.markdown("**실행 상태**")
        st.write("🟢 데이터 탐색 가능")
        st.write("🟢 2025 저장 결과 가능")
        st.write("🟢 LLM 설정 감지" if status["configured"] else "⚪ LLM 연결 필요")
        st.caption("질문과 API 응답은 기본적으로 영구 저장하지 않고 현재 Streamlit 세션에서만 관리합니다.")
    {"홈": _home, "데이터 탐색": _data_explorer, "예측 분석": _prediction, "이상후보 분석": _anomaly, "AI 분석 챗봇": _chat}[page]()


if __name__ == "__main__":
    main()
