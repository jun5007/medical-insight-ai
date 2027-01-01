[한국어 / Original README](README.md) | **English overview**

# Medical Insight AI

**Individual project — tool-calling LLM prototype for exploring regional asthma-related data.** All public values are synthetic, including forecasts. The app does not provide medical advice or generate new forecasts.

## Design
Question → LLM selects an allowlisted tool → schema validation → pandas calculation → LLM response and claims → deterministic claim verification. Five tools are permitted; failed verification blocks the response. Missing data remain distinct from zero, unsupported aggregations are rejected, and tool calls are bounded. The check only covers submitted claims, not every number or interpretation in free text.

![Synthetic data demo](docs/images/anomaly.png)

## Run
Python 3.11:
```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest discover -s tests -v
python scripts/run_llm_evaluation.py
```
Activate the virtual environment before installing. The last command checks reference answers without calling APIs. The optional live mode uses LLM_PROVIDER, LLM_MODEL, LLM_API_KEY and, for compatible servers, LLM_BASE_URL. Never commit keys. Live calls may incur cost, require consent, and are not part of CI. See the Korean README for the explicit live command and coverage-scoring semantics.

## Evaluation
[32 evaluation cases](evaluation/llm_eval_cases.json) cover retrieval, comparisons, trends, anomalies, clarification and refusal. Reference answers are calculated independently from synthetic tables. Offline tests use mock providers and verify schemas, calculations and error handling. **Live LLM answer accuracy has not been measured**; automatic scores are proxies and require human review. Docker startup verification is not a production or model quality test.

## Contribution
I developed this individual project using Codex; Claude assisted synthetic data generation, public packaging and documentation. The separate [forecasting research](https://github.com/jun5007/asthma-medication-forecast) provides the actual public-data modeling context. No original research data are included here.

## Further details
The original README remains the canonical full documentation; this concise English companion preserves the verified scope and limitations. [Portfolio](https://jun5007.github.io/) · [GitHub profile](https://github.com/jun5007)

### Additional evaluation diagnostic (2027-01-01)
The existing automated answer-accuracy proxy may score correctly grounded tool results even when the prose omits the requested values. A scripted provider returned generic prose and scored 32/32 on the proxy but mentioned 0/62 expected numeric data values. The new `numeric_mention_coverage` reports signed numeric mention coverage separately, not semantic correctness. All 32 stored ground-truth cases and six new regression tests were checked locally. No real LLM was invoked.
