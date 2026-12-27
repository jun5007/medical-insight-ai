FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt && pip check
COPY app.py .
COPY medical_insight_service medical_insight_service
COPY .streamlit/config.toml .streamlit/config.toml
COPY scripts/make_sample_data.py scripts/make_sample_data.py
COPY evaluation/llm_eval_cases.json evaluation/llm_eval_cases.json
RUN mkdir -p sample_data && python scripts/make_sample_data.py
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER 10001
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
