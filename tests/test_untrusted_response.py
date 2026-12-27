"""Regression tests: malformed provider JSON must never escape as an exception."""
import json
import unittest
from medical_insight_service import MedicalInsightAgent, ModelReply
from medical_insight_service.validation import validate_model_payload

def payload(**overrides):
    return {"status":"needs_clarification","answer":"지역을 지정해 주세요","claims":[],
            "warnings":[],"error":None,**overrides}

class Provider:
    def __init__(self, body):
        self.body = body
    def complete(self, messages, tools, response_format):
        return ModelReply(content=self.body)

class UntrustedResponseTests(unittest.TestCase):
    def test_schema_failures_are_safe_errors(self):
        for value in ([], None, "string", payload(status=[]), payload(warnings=[{}]),
                      payload(error="bad"), payload(claims=[{"tool_index":0,"path":"x","value":[]}])):
            with self.subTest(value=value):
                result = MedicalInsightAgent(Provider(json.dumps(value))).run("테스트")
                self.assertEqual(result["error"]["code"], "ANSWER_VALIDATION_FAILED")
                self.assertEqual(result["validation"]["status"], "failed")
                json.dumps(result, allow_nan=False)

    def test_nonstandard_json_constant_is_rejected(self):
        body = json.dumps(payload(warnings=[float("nan")]))
        result = MedicalInsightAgent(Provider(body)).run("테스트")
        self.assertEqual(result["error"]["code"], "LLM_RESPONSE_INVALID")

    def test_failed_tools_are_not_success_evidence(self):
        result = validate_model_payload(payload(status="ok"), [{"status":"error"}])
        self.assertEqual(result["status"], "failed")

    def test_negative_index_and_duplicate_claim_are_rejected(self):
        tools = [{"status":"ok","data":[1]}]
        claim = {"tool_index":0,"path":"data.0","value":1}
        for claims in ([{**claim,"path":"data.-1"}], [claim,claim]):
            self.assertEqual(validate_model_payload(payload(status="ok",claims=claims),tools)["status"],"failed")

    def test_valid_clarification_still_passes(self):
        result = MedicalInsightAgent(Provider(json.dumps(payload()))).run("테스트")
        self.assertEqual(result["status"], "needs_clarification")
