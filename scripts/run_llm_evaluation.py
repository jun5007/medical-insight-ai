"""평가 질문을 실제 LLM에 보내고 채점한다. --run이 없으면 API를 호출하지 않는다."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medical_insight_service import MedicalInsightAgent, load_eval_cases, score_evaluation, validate_ground_truth
from medical_insight_service.evaluation import (
    RECOMMENDED_INITIAL_QUESTIONS, RECOMMENDED_INITIAL_REQUESTS, run_cases,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="실제 API를 호출한다(요금 발생 가능)")
    parser.add_argument("--questions", type=int, default=RECOMMENDED_INITIAL_QUESTIONS)
    parser.add_argument("--max-requests", type=int, default=RECOMMENDED_INITIAL_REQUESTS)
    parser.add_argument("--output", type=Path, help="질문별 결과를 저장할 JSON")
    args = parser.parse_args()
    if args.questions < 1 or args.max_requests < 1:
        parser.error("질문 수와 요청 상한은 1 이상이어야 합니다.")

    cases = load_eval_cases()
    truth = validate_ground_truth(cases)
    if truth["status"] != "passed":
        print(json.dumps(truth, ensure_ascii=False, indent=2))
        return 1
    cases = cases[:args.questions]
    print(f"정답 검증 통과. 질문 {len(cases)}개, 모델 요청 상한 {args.max_requests}회")
    if not args.run:
        print("API를 호출하지 않았습니다. 실제로 측정하려면 --run을 붙이세요(요금 발생 가능).")
        return 0

    agent = MedicalInsightAgent.from_environment()
    if agent.provider is None:
        print("LLM 환경변수가 설정되지 않았습니다. README의 실행 안내를 확인하세요.")
        return 1
    agent.max_session_requests = args.max_requests
    records = run_cases(agent, cases)
    report = {"model": agent.config.model, "planned": len(cases), "metrics": score_evaluation(cases, records)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report | {"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
