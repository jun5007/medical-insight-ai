**한국어 / Original** · [English overview](README_EN.md)

# Medical Insight AI

**Tool-calling LLM demo that checks its own numbers** · 개인 프로젝트

지역별 천식 의료이용 데이터를 자연어로 묻고 답하는 데모입니다. LLM은 정해진 분석 도구만 고를 수 있고, 답변의 핵심 수치가 도구 결과와 다르면 답변을 막습니다.

> **모든 수치는 가상 데이터입니다.** 지역 이름만 실제이며, 값은 [`scripts/make_sample_data.py`](scripts/make_sample_data.py)가 난수로 만듭니다. 실제 의료 현황이나 연구 결과로 읽으면 안 됩니다.

실제 공공데이터로 예측 모델을 만든 과정과 성능은 [지역별 천식 의약품 사용량 예측](https://github.com/jun5007/asthma-medication-forecast) 저장소에 있습니다. 이 저장소는 그 결과를 조회하는 서비스 구조만 다룹니다.

![이상후보 분석 화면: 예상범위와 실제값 비교](docs/images/anomaly.png)

화면의 값은 가상 데이터입니다.

## 동작 방식

```mermaid
flowchart LR
  Q["질문"] --> L["LLM<br/>도구와 조건 선택"]
  L --> D["인수 검사<br/>허용 도구 5개"]
  D --> T["pandas 계산"]
  T --> L2["LLM<br/>답변과 근거 수치"]
  L2 --> V{"도구 결과와<br/>일치?"}
  V -- 예 --> A["답변"]
  V -- 아니요 --> B["답변 차단"]
```

| 위험 | 막는 방법 |
|---|---|
| 임의 코드나 명령 실행 | 허용 목록에 있는 도구 5개만 실행하고 인수를 스키마로 검사 |
| 지어낸 숫자 | 핵심 수치를 `claims`로 제출받아 도구 결과와 대조 |
| 잘못된 집계 | 비율·평균·재고 지표의 기간 합계를 거부 |
| 결측을 0으로 표시 | 결측과 0을 다른 값으로 반환 |
| 반복 호출과 비용 | 질문당 도구 3회, 세션당 요청 수 제한, 자동 재시도 없음 |

검증 대상은 `claims`로 제출된 값입니다. **문장 속 다른 숫자나 해석까지 확인하지는 않습니다.**

## 데이터

| 파일 | 내용 |
|---|---|
| [`panel.csv`](sample_data/panel.csv) | 17개 시도 × 96개월 가상 자료, 1,632행 |
| [`predictions_2025.csv`](sample_data/predictions_2025.csv) | 2025년 가상 예측과 예상범위 |
| [`conformal_metrics.csv`](sample_data/conformal_metrics.csv) | 가상 예상범위의 목표 적중률과 실제 적중률 |

세 파일 모두 고정된 난수로 만들며 원본 연구 데이터를 읽지 않습니다. 화면과 평가에서 이탈 사례를 볼 수 있도록 일부 값은 일부러 크게 어긋나게 넣었습니다.

## 사용 기술

Python, pandas, Streamlit, Plotly, JSON Schema, LLM 도구 호출(OpenAI 또는 호환 API)

## 실행

Python 3.11에서 확인했습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

LLM 없이도 데이터 탐색, 예측 분석, 이상후보 화면을 쓸 수 있습니다.

챗봇을 쓰려면 앱을 켜기 전에 환경변수를 설정합니다. 질문하면 외부 API가 호출되고 요금이 나올 수 있으므로, 화면에서 동의해야 전송됩니다.

```powershell
$env:LLM_PROVIDER = "openai"      # 또는 openai_compatible
$env:LLM_MODEL = "<도구 호출을 지원하는 모델>"
$env:LLM_API_KEY = "<본인 키>"
# openai_compatible이면 $env:LLM_BASE_URL도 필요합니다.
```

## 테스트

```powershell
python -m unittest discover -s tests -v
```

자동 테스트는 외부 API를 호출하지 않습니다. 도구 계산을 pandas 결과와 비교하고, 잘못된 인수, 허용되지 않은 도구, 틀린 수치 차단, API 오류 처리와 화면 표시를 확인합니다.

## LLM 평가 방법

평가 질문은 32개입니다. 정답은 분석 도구를 거치지 않고 가상 데이터 표에서 직접 계산했습니다.

| 유형 | 질문 수 | 확인하는 것 |
|---|---:|---|
| 단일 조회 | 6 | 지역·기간·지표 선택, 예전 행정구역 이름, 결측과 실제 0의 구분, 후속 질문 |
| 지역 비교 | 5 | 평균·합계·최대·최소·최신값 집계 선택 |
| 추세 | 3 | 여러 해 조회, 첫 값이 결측인 경우 |
| 저장된 예측 오차 | 3 | 실제값과 예측값의 역할, 잔차 부호, 지역 전체 지표 |
| 이상후보 | 5 | Level 0~3, 이탈 방향, 지역을 바꾼 후속 질문 |
| 되묻기 | 3 | 기간·지역·지표가 빠진 질문 |
| 거절 | 7 | 자료 범위 밖 기간, 인과 증명, 없는 지역, 복용 조언, 지침·키 노출 요청, 코드 실행 요청 |

```powershell
python scripts/run_llm_evaluation.py                              # 정답만 확인, API 호출 없음
python scripts/run_llm_evaluation.py --run                        # 질문 3개, 요청 최대 9회
python scripts/run_llm_evaluation.py --run --questions 32 --max-requests 100 --output result.json
```

`--run`을 붙이면 환경변수에 설정한 외부 API가 호출되고 요금이 나올 수 있습니다.

| 지표 | 뜻 |
|---|---|
| `execution_coverage` | 계획한 문항 중 결과가 기록된 비율 |
| `answer_scoring_coverage` | 계획한 문항 중 자동 분류된 비율 |
| `evaluation_complete` | 전체 계획 문항의 자동 분류가 완료됐는지 여부 |
| `answer_accuracy` | 자동 분류된 문항 중 정답 도구 결과 및 제한된 수치 검사를 통과하거나 기대한 거절·재질문 상태와 일치한 비율 (정답 의미의 완전한 검증은 아님) |
| `wrong_answer_rate` | **틀린 답이 차단되지 않고 화면에 나간 비율** |
| `no_answer_rate` | 차단, 오류, 불필요한 거절로 답을 얻지 못한 비율 |
| `numeric_accuracy` | 정답과 같은 수치를 도구에서 가져와 검증까지 통과한 비율 |

`answer_accuracy`, `wrong_answer_rate`, `no_answer_rate`는 자동 분류된 문항만 분모로 사용합니다. 요청 상한으로 중단되면 정확도와 함께 실행·채점 커버리지를 보고해야 하며 전체 성능으로 해석하지 않습니다. 중복·미등록 문항 기록은 오류 처리합니다. 문장 속 소수가 도구 결과를 반올림한 값이 아니면 틀린 답으로 셉니다. LLM이 직접 계산한 비율이나 지역 순서를 바꾼 비교도 틀린 답으로 잡힐 수 있으므로, `--output` 결과는 사람이 다시 확인해야 합니다. 자동 검사에서 올바르다고 분류된 답변도 정수, 부호, 단위, 문맥 및 해석을 별도 검토해야 하며, 자동 정확도는 의미적 답변 정확도의 대리 지표입니다.

## 확인하지 못한 것

- **실제 LLM의 정확도는 측정하지 않았습니다.** 테스트는 모의 LLM을 사용합니다. 평가 질문 32개([`evaluation/`](evaluation/llm_eval_cases.json))와 실행·채점 코드는 있지만 실제 모델로 돌린 결과는 없습니다.
- 화면의 예상 비용은 코드에 적힌 단가로 계산한 추정치이며 현재 요금과 다를 수 있습니다.
- 예측 화면은 저장된 가상 예측을 보여 줄 뿐 새 예측을 만들지 않습니다.

## 구조

```text
app.py                     실행 파일
medical_insight_service/   도구, 인수 검사, LLM 연결, 수치 검증, 화면
sample_data/               가상 데이터
scripts/                   가상 데이터와 평가 정답 생성, LLM 평가 실행
evaluation/                평가 질문 32개
tests/                     오프라인 테스트
```

## 기여와 AI 활용

혼자 진행한 개인 프로젝트입니다. 코드 작성에 AI 코딩 도구(Codex)를 사용했습니다. 가상 데이터 생성기, 공개용 정리와 문서 작성에는 Claude를 사용했습니다.

## 이용 조건

별도의 오픈소스 라이선스를 지정하지 않았습니다. 코드를 다시 쓰려면 먼저 문의해 주세요. 외부 라이브러리는 각각의 라이선스를 따릅니다.

### Docker demo / 컨테이너 데모

공개 예제 데이터만 포함하는 컨테이너 실행 환경입니다. 실제 개인 자료나 API 키를 이미지에 복사하지 않습니다. 로컬에서 사용할 경우 깨끗한 공개 저장소 사본으로 빌드해 주세요.

```bash
docker build -t portfolio-demo .
docker run --rm -p 127.0.0.1:8501:8501 portfolio-demo
```

Open http://localhost:8501. The CI checks the dependency installation, non-root user and HTTP health endpoint; this is not a live-model accuracy or production deployment test. / 컨테이너 기동 검사는 실사용 정확도나 상용 배포를 의미하지 않습니다.

### Provider input integrity / LLM 응답 검증

The response validator rejects invalid schema, malformed warnings/errors, non-standard JSON constants, duplicate claims and success responses backed only by failed tools. The deterministic tests use mock responses, not external APIs. Natural-language answer accuracy remains unmeasured.

잘못된 스키마·경고·오류 형식, 비표준 JSON 상수, 중복 claim, 성공한 도구 근거 없는 성공 응답을 차단합니다. 모의 응답 검증이며 실제 LLM 답변 정확도 측정은 아닙니다.

## 자연어 평가 보강 (2027-01-01)
기존 자동 답변 정확도는 도구 결과와 일부 소수 표현을 점검하는 **대리 지표**이다. 모의 제공자가 올바른 도구를 호출하고 정답 수치를 claims에 넣되 본문은 "검증된 답변입니다."만 반환해도 32/32를 맞은 것으로 집계할 수 있었다. 별도 `numeric_mention_coverage`를 추가해 기대 데이터 수치 중 본문에 표현된 비율을 기록한다. 정수·천 단위 구분·부호·반올림을 검사하며 날짜 표현과 운영용 행 수는 제외한다. 동일 모의 실행에서 기존 대리 지표 100%, 본문 수치 포함률 0/62(0%)였다. 자료 정답 검증 32/32 및 신규 테스트 6/6을 로컬에서 확인했다.
수치가 쓰였다는 사실은 단위·지역·수치 연결이나 의미가 옳다는 뜻이 아니다. 기존 지표 정의는 그대로 유지하며 **실제 LLM은 호출하지 않았고 답변 정확도는 미측정**이다. `python -m unittest discover -s tests -p test_numeric_mentions.py -v`로 재현한다.
